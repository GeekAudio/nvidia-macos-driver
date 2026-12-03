#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "include/cuda_runtime_api.h"
#include "include/cusolverDn.h"
#include "kernels/cusolver/cholesky_abi.h"
#include "kernels/cusolver/complex_gesvd_abi.h"
#include "kernels/cusolver/complex_unmqr_abi.h"
#include "kernels/cusolver/eigen_abi.h"
#include "kernels/cusolver/gesvd_abi.h"
#include "kernels/cusolver/gesvda_abi.h"
#include "kernels/cusolver/gesvdj_abi.h"
#include "kernels/cusolver/geqrf_abi.h"
#include "kernels/cusolver/lu_abi.h"
#include "kernels/cusolver/orgqr_abi.h"
#include "kernels/cusolver/ormqr_abi.h"
#include "kernels/cusolver/potri_abi.h"
#include "kernels/cusolver/sytrf_abi.h"
#include "kernels/cusolver/sytrs_abi.h"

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

enum solver_kernel {
    FACTOR_F32, FACTOR_F64, SOLVE_F32, SOLVE_F64, QR_F32, QR_F64,
    QR_COPY_F32, QR_COPY_F64, QR_ORGQR_F32, QR_ORGQR_F64,
    QR_ORMQR_F32, QR_ORMQR_F64,
    POTRI_F32, POTRI_F64,
    FACTOR_BATCH_F32, FACTOR_BATCH_F64, SOLVE_BATCH_F32, SOLVE_BATCH_F64,
    FACTOR_C32, FACTOR_C64, SOLVE_C32, SOLVE_C64,
    FACTOR_BATCH_C32, FACTOR_BATCH_C64, SOLVE_BATCH_C32, SOLVE_BATCH_C64,
    QR_C32, QR_C64,
    QR_COPY_C32, QR_COPY_C64, QR_UNGQR_C32, QR_UNGQR_C64,
    QR_UNMQR_C32, QR_UNMQR_C64,
    EIGEN_S32, EIGEN_S64, EIGEN_C32, EIGEN_C64,
    EIGEN_JACOBI_S32, EIGEN_JACOBI_S64,
    EIGEN_JACOBI_C32, EIGEN_JACOBI_C64,
    GESVD_F32, GESVD_F64, GESVD_C32, GESVD_C64,
    GESVDA_S32, GESVDA_S64, GESVDA_C32, GESVDA_C64,
    SYTRS_S32, SYTRS_S64, SYTRS_C32, SYTRS_C64,
    SYTRF_S32, SYTRF_S64, SYTRF_C32, SYTRF_C64,
    GESVDJ_S32_COMPUTE, GESVDJ_S64_COMPUTE,
    GESVDJ_C32_COMPUTE, GESVDJ_C64_COMPUTE,
    GESVDJ_S32_FINISH, GESVDJ_S64_FINISH,
    GESVDJ_C32_FINISH, GESVDJ_C64_FINISH,
    SOLVER_KERNEL_COUNT
};

enum solver_image {
    CHOLESKY_IMAGE, LU_IMAGE, QR_IMAGE, ORGQR_IMAGE, ORMQR_IMAGE,
    POTRI_IMAGE, COMPLEX_CHOLESKY_IMAGE, COMPLEX_QR_IMAGE,
    COMPLEX_ORGQR_IMAGE, COMPLEX_UNMQR_IMAGE,
    EIGEN_IMAGE,
    GESVD_IMAGE, COMPLEX_GESVD_IMAGE,
    GESVDA_IMAGE,
    SYTRS_IMAGE,
    SYTRF_IMAGE,
    GESVDJ_IMAGE,
    SOLVER_IMAGE_COUNT
};

static const struct {
    const char *path_override;
    const char *filename;
    unsigned int threads;
    const char *entries[SOLVER_KERNEL_COUNT];
} solver_images[SOLVER_IMAGE_COUNT] = {
    [CHOLESKY_IMAGE] = {
        "NVK_CUSOLVER_CUBIN", "cholesky.sm_86.cubin", NVK_CUSOLVER_CHOLESKY_THREADS,
        .entries = {
            [FACTOR_F32] = "nvk_cusolver_spotrf",
            [FACTOR_F64] = "nvk_cusolver_dpotrf",
            [SOLVE_F32] = "nvk_cusolver_spotrs",
            [SOLVE_F64] = "nvk_cusolver_dpotrs",
            [FACTOR_BATCH_F32] = "nvk_cusolver_spotrf_batched",
            [FACTOR_BATCH_F64] = "nvk_cusolver_dpotrf_batched",
            [SOLVE_BATCH_F32] = "nvk_cusolver_spotrs_batched",
            [SOLVE_BATCH_F64] = "nvk_cusolver_dpotrs_batched"
        }
    },
    [COMPLEX_CHOLESKY_IMAGE] = {
        "NVK_CUSOLVER_COMPLEX_CUBIN", "complex_cholesky.sm_86.cubin",
        NVK_CUSOLVER_CHOLESKY_THREADS,
        .entries = {
            [FACTOR_C32] = "nvk_cusolver_cpotrf",
            [FACTOR_C64] = "nvk_cusolver_zpotrf",
            [SOLVE_C32] = "nvk_cusolver_cpotrs",
            [SOLVE_C64] = "nvk_cusolver_zpotrs",
            [FACTOR_BATCH_C32] = "nvk_cusolver_cpotrf_batched",
            [FACTOR_BATCH_C64] = "nvk_cusolver_zpotrf_batched",
            [SOLVE_BATCH_C32] = "nvk_cusolver_cpotrs_batched",
            [SOLVE_BATCH_C64] = "nvk_cusolver_zpotrs_batched"
        }
    },
    [COMPLEX_QR_IMAGE] = {
        "NVK_CUSOLVER_COMPLEX_GEQRF_CUBIN", "complex_geqrf.sm_86.cubin",
        NVK_CUSOLVER_GEQRF_THREADS,
        .entries = {
            [QR_C32] = "nvk_cusolver_cgeqrf",
            [QR_C64] = "nvk_cusolver_zgeqrf"
        }
    },
    [COMPLEX_ORGQR_IMAGE] = {
        "NVK_CUSOLVER_COMPLEX_UNGQR_CUBIN", "complex_ungqr.sm_86.cubin",
        NVK_CUSOLVER_ORGQR_THREADS,
        .entries = {
            [QR_COPY_C32] = "nvk_cusolver_cungqr_copy",
            [QR_COPY_C64] = "nvk_cusolver_zungqr_copy",
            [QR_UNGQR_C32] = "nvk_cusolver_cungqr",
            [QR_UNGQR_C64] = "nvk_cusolver_zungqr"
        }
    },
    [COMPLEX_UNMQR_IMAGE] = {
        "NVK_CUSOLVER_COMPLEX_UNMQR_CUBIN", "complex_unmqr.sm_86.cubin",
        NVK_CUSOLVER_COMPLEX_UNMQR_THREADS,
        .entries = {
            [QR_UNMQR_C32] = "nvk_cusolver_cunmqr",
            [QR_UNMQR_C64] = "nvk_cusolver_zunmqr"
        }
    },
    [LU_IMAGE] = {
        "NVK_CUSOLVER_LU_CUBIN", "lu.sm_86.cubin", NVK_CUSOLVER_LU_THREADS,
        .entries = {
            [FACTOR_F32] = "nvk_cusolver_sgetrf",
            [FACTOR_F64] = "nvk_cusolver_dgetrf",
            [SOLVE_F32] = "nvk_cusolver_sgetrs",
            [SOLVE_F64] = "nvk_cusolver_dgetrs",
            [FACTOR_C32] = "nvk_cusolver_cgetrf",
            [FACTOR_C64] = "nvk_cusolver_zgetrf",
            [SOLVE_C32] = "nvk_cusolver_cgetrs",
            [SOLVE_C64] = "nvk_cusolver_zgetrs"
        }
    },
    [QR_IMAGE] = {
        "NVK_CUSOLVER_GEQRF_CUBIN", "geqrf.sm_86.cubin", NVK_CUSOLVER_GEQRF_THREADS,
        {NULL, NULL, NULL, NULL, "nvk_cusolver_sgeqrf", "nvk_cusolver_dgeqrf"}
    },
    [ORGQR_IMAGE] = {
        "NVK_CUSOLVER_ORGQR_CUBIN", "orgqr.sm_86.cubin", NVK_CUSOLVER_ORGQR_THREADS,
        {NULL, NULL, NULL, NULL, NULL, NULL,
         "nvk_cusolver_sorgqr_copy", "nvk_cusolver_dorgqr_copy",
         "nvk_cusolver_sorgqr", "nvk_cusolver_dorgqr"}
    },
    [ORMQR_IMAGE] = {
        "NVK_CUSOLVER_ORMQR_CUBIN", "ormqr.sm_86.cubin", NVK_CUSOLVER_ORMQR_THREADS,
        {NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
         "nvk_cusolver_sormqr", "nvk_cusolver_dormqr"}
    },
    [POTRI_IMAGE] = {
        "NVK_CUSOLVER_POTRI_CUBIN", "potri.sm_86.cubin", NVK_CUSOLVER_POTRI_THREADS,
        {NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
         "nvk_cusolver_spotri", "nvk_cusolver_dpotri"}
    },
    [EIGEN_IMAGE] = {
        "NVK_CUSOLVER_EIGEN_CUBIN", "eigen.sm_86.cubin",
        NVK_CUSOLVER_EIGEN_THREADS,
        .entries = {
            [EIGEN_S32] = "nvk_cusolver_ssyevd",
            [EIGEN_S64] = "nvk_cusolver_dsyevd",
            [EIGEN_C32] = "nvk_cusolver_cheevd",
            [EIGEN_C64] = "nvk_cusolver_zheevd",
            [EIGEN_JACOBI_S32] = "nvk_cusolver_ssyevj",
            [EIGEN_JACOBI_S64] = "nvk_cusolver_dsyevj",
            [EIGEN_JACOBI_C32] = "nvk_cusolver_cheevj",
            [EIGEN_JACOBI_C64] = "nvk_cusolver_zheevj"
        }
    },
    [GESVD_IMAGE] = {
        "NVK_CUSOLVER_GESVD_CUBIN", "gesvd.sm_86.cubin",
        NVK_CUSOLVER_GESVD_THREADS,
        .entries = {
            [GESVD_F32] = "nvk_cusolver_sgesvd",
            [GESVD_F64] = "nvk_cusolver_dgesvd"
        }
    },
    [COMPLEX_GESVD_IMAGE] = {
        "NVK_CUSOLVER_COMPLEX_GESVD_CUBIN", "complex_gesvd.sm_86.cubin",
        NVK_CUSOLVER_COMPLEX_GESVD_THREADS,
        .entries = {
            [GESVD_C32] = "nvk_cusolver_cgesvd",
            [GESVD_C64] = "nvk_cusolver_zgesvd"
        }
    },
    [GESVDA_IMAGE] = {
        "NVK_CUSOLVER_GESVDA_CUBIN", "gesvda.sm_86.cubin",
        NVK_CUSOLVER_GESVDA_THREADS,
        .entries = {
            [GESVDA_S32] = "nvk_cusolver_sgesvda_f32",
            [GESVDA_S64] = "nvk_cusolver_sgesvda_f64",
            [GESVDA_C32] = "nvk_cusolver_sgesvda_c32",
            [GESVDA_C64] = "nvk_cusolver_sgesvda_c64"
        }
    },
    [SYTRS_IMAGE] = {
        "NVK_CUSOLVER_SYTRS_CUBIN", "sytrs.sm_86.cubin",
        NVK_CUSOLVER_SYTRS_THREADS,
        .entries = {
            [SYTRS_S32] = "nvk_cusolver_ssytrs",
            [SYTRS_S64] = "nvk_cusolver_dsytrs",
            [SYTRS_C32] = "nvk_cusolver_csytrs",
            [SYTRS_C64] = "nvk_cusolver_zsytrs"
        }
    },
    [SYTRF_IMAGE] = {
        "NVK_CUSOLVER_SYTRF_CUBIN", "sytrf.sm_86.cubin",
        NVK_CUSOLVER_SYTRF_THREADS,
        .entries = {
            [SYTRF_S32] = "nvk_cusolver_ssytrf",
            [SYTRF_S64] = "nvk_cusolver_dsytrf",
            [SYTRF_C32] = "nvk_cusolver_csytrf",
            [SYTRF_C64] = "nvk_cusolver_zsytrf"
        }
    },
    [GESVDJ_IMAGE] = {
        "NVK_CUSOLVER_GESVDJ_CUBIN", "gesvdj.sm_86.cubin",
        NVK_CUSOLVER_GESVDJ_THREADS,
        .entries = {
            [GESVDJ_S32_COMPUTE] = "nvk_cusolver_sgesvdj_compute",
            [GESVDJ_S64_COMPUTE] = "nvk_cusolver_dgesvdj_compute",
            [GESVDJ_C32_COMPUTE] = "nvk_cusolver_cgesvdj_compute",
            [GESVDJ_C64_COMPUTE] = "nvk_cusolver_zgesvdj_compute",
            [GESVDJ_S32_FINISH] = "nvk_cusolver_sgesvdj_finish",
            [GESVDJ_S64_FINISH] = "nvk_cusolver_dgesvdj_finish",
            [GESVDJ_C32_FINISH] = "nvk_cusolver_cgesvdj_finish",
            [GESVDJ_C64_FINISH] = "nvk_cusolver_zgesvdj_finish"
        }
    }
};

struct solver_module {
    CUmodule module;
    CUfunction functions[SOLVER_KERNEL_COUNT];
};

struct cusolverDnContext {
    CUcontext context;
    unsigned long long context_id;
    CUstream stream;
    struct solver_module images[SOLVER_IMAGE_COUNT];
    struct cusolverDnContext *next;
};

struct cusolverDnParams {
    struct cusolverDnParams *next;
};

struct syevjInfo {
    struct syevjInfo *next;
    double tolerance;
    int tolerance_set;
    int max_sweeps;
    int sort_eig;
    CUcontext device_context;
    unsigned long long device_context_id;
    CUdeviceptr device_residual;
    CUdeviceptr device_sweeps;
    int last_was_batched;
};

static cusolverDnHandle_t handles;
static cusolverDnParams_t parameters;
static pthread_mutex_t parameters_lock = PTHREAD_MUTEX_INITIALIZER;
static syevjInfo_t syevj_infos;
static pthread_mutex_t syevj_infos_lock = PTHREAD_MUTEX_INITIALIZER;

/*
 * This recursive component lock spans each public cuSOLVER call. It protects
 * handle registration, per-handle module/stream state, and the lookup-to-use
 * lifetime of parameter and Jacobi info objects. Lock order is:
 * solver_api_lock -> one existing registry lock -> Driver state lock.
 * No code may acquire solver_api_lock while holding a registry or Driver lock.
 */
static pthread_once_t solver_api_lock_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t solver_api_lock;
static int solver_api_lock_init_status;

struct solver_api_scope {
    bool locked;
};

static void solver_api_lock_initialize(void)
{
    pthread_mutexattr_t attributes;
    int status = pthread_mutexattr_init(&attributes);
    if (status != 0) {
        solver_api_lock_init_status = status;
        return;
    }
    status = pthread_mutexattr_settype(&attributes, PTHREAD_MUTEX_RECURSIVE);
    if (status == 0)
        status = pthread_mutex_init(&solver_api_lock, &attributes);
    (void)pthread_mutexattr_destroy(&attributes);
    solver_api_lock_init_status = status;
}

static int solver_api_scope_enter(struct solver_api_scope *scope)
{
    scope->locked = false;
    int status = pthread_once(&solver_api_lock_once, solver_api_lock_initialize);
    if (status == 0)
        status = solver_api_lock_init_status;
    if (status == 0)
        status = pthread_mutex_lock(&solver_api_lock);
    if (status == 0)
        scope->locked = true;
    return status;
}

static void solver_api_scope_leave(struct solver_api_scope *scope)
{
    if (scope->locked) {
        scope->locked = false;
        (void)pthread_mutex_unlock(&solver_api_lock);
    }
}

#define CUSOLVER_API_GUARD \
    struct solver_api_scope solver_scope \
        __attribute__((cleanup(solver_api_scope_leave))) = {0}; \
    if (solver_api_scope_enter(&solver_scope) != 0) \
        return CUSOLVER_STATUS_INTERNAL_ERROR

static cusolverStatus_t from_driver(CUresult result)
{
    switch (result) {
    case CUDA_SUCCESS: return CUSOLVER_STATUS_SUCCESS;
    case CUDA_ERROR_OUT_OF_MEMORY: return CUSOLVER_STATUS_ALLOC_FAILED;
    case CUDA_ERROR_NOT_INITIALIZED:
    case CUDA_ERROR_DEINITIALIZED: return CUSOLVER_STATUS_NOT_INITIALIZED;
    case CUDA_ERROR_INVALID_VALUE:
    case CUDA_ERROR_INVALID_HANDLE:
    case CUDA_ERROR_INVALID_CONTEXT: return CUSOLVER_STATUS_INVALID_VALUE;
    case CUDA_ERROR_NO_BINARY_FOR_GPU: return CUSOLVER_STATUS_ARCH_MISMATCH;
    case CUDA_ERROR_NOT_SUPPORTED: return CUSOLVER_STATUS_NOT_SUPPORTED;
    default: return CUSOLVER_STATUS_EXECUTION_FAILED;
    }
}

static cusolverDnHandle_t *handle_link(cusolverDnHandle_t candidate)
{
    cusolverDnHandle_t *link = &handles;
    while (*link && *link != candidate)
        link = &(*link)->next;
    return link;
}

static cusolverStatus_t validate_handle(cusolverDnHandle_t handle)
{
    CUresult result = cuInit(0);
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    if (!*handle_link(handle))
        return CUSOLVER_STATUS_NOT_INITIALIZED;
    CUcontext current;
    unsigned long long id;
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != handle->context ||
        cuCtxGetId(current, &id) != CUDA_SUCCESS || id != handle->context_id)
        return CUSOLVER_STATUS_NOT_INITIALIZED;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverGetProperty(libraryPropertyType type, int *value)
{
    CUSOLVER_API_GUARD;
    if (!value)
        return CUSOLVER_STATUS_INVALID_VALUE;
    switch (type) {
    case MAJOR_VERSION: *value = CUSOLVER_VER_MAJOR; break;
    case MINOR_VERSION: *value = CUSOLVER_VER_MINOR; break;
    case PATCH_LEVEL: *value = CUSOLVER_VER_PATCH; break;
    default: return CUSOLVER_STATUS_INVALID_VALUE;
    }
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverGetVersion(int *version)
{
    CUSOLVER_API_GUARD;
    if (!version)
        return CUSOLVER_STATUS_INVALID_VALUE;
    *version = CUSOLVER_VERSION;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnCreate(cusolverDnHandle_t *out)
{
    CUSOLVER_API_GUARD;
    if (!out)
        return CUSOLVER_STATUS_INVALID_VALUE;
    *out = NULL;
    int device;
    if (cudaGetDevice(&device) != cudaSuccess)
        return CUSOLVER_STATUS_NOT_INITIALIZED;
    CUcontext context;
    unsigned long long id;
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context ||
        cuCtxGetId(context, &id) != CUDA_SUCCESS)
        return CUSOLVER_STATUS_NOT_INITIALIZED;
    cusolverDnHandle_t handle = calloc(1, sizeof(*handle));
    if (!handle)
        return CUSOLVER_STATUS_ALLOC_FAILED;
    handle->context = context;
    handle->context_id = id;
    handle->next = handles;
    handles = handle;
    *out = handle;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnDestroy(cusolverDnHandle_t handle)
{
    CUSOLVER_API_GUARD;
    CUresult result = cuInit(0);
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    cusolverDnHandle_t *link = handle_link(handle);
    if (!*link)
        return CUSOLVER_STATUS_NOT_INITIALIZED;
    unsigned long long id;
    result = cuCtxGetId(handle->context, &id);
    if (result == CUDA_SUCCESS && id == handle->context_id) {
        for (size_t i = 0; i < SOLVER_IMAGE_COUNT; ++i) {
            if (!handle->images[i].module)
                continue;
            cusolverStatus_t status = validate_handle(handle);
            if (status != CUSOLVER_STATUS_SUCCESS)
                return status;
            result = cuModuleUnload(handle->images[i].module);
            if (result != CUDA_SUCCESS)
                return from_driver(result);
            handle->images[i].module = NULL;
        }
    } else if (result != CUDA_SUCCESS && result != CUDA_ERROR_INVALID_CONTEXT) {
        return from_driver(result);
    }
    *link = handle->next;
    free(handle);
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnSetStream(cusolverDnHandle_t handle, cudaStream_t stream)
{
    CUSOLVER_API_GUARD;
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    unsigned int flags;
    CUresult result = cuStreamGetFlags(stream, &flags);
    if (result == CUDA_SUCCESS)
        handle->stream = stream;
    return from_driver(result);
}

cusolverStatus_t CUSOLVERAPI cusolverDnGetStream(cusolverDnHandle_t handle, cudaStream_t *stream)
{
    CUSOLVER_API_GUARD;
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (!stream)
        return CUSOLVER_STATUS_INVALID_VALUE;
    *stream = handle->stream;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverDnParams_t *params_link(cusolverDnParams_t candidate)
{
    cusolverDnParams_t *link = &parameters;
    while (*link && *link != candidate)
        link = &(*link)->next;
    return link;
}

static bool valid_params(cusolverDnParams_t params)
{
    if (!params)
        return true;
    pthread_mutex_lock(&parameters_lock);
    const bool valid = *params_link(params) != NULL;
    pthread_mutex_unlock(&parameters_lock);
    return valid;
}

cusolverStatus_t CUSOLVERAPI cusolverDnCreateParams(cusolverDnParams_t *out)
{
    CUSOLVER_API_GUARD;
    if (!out)
        return CUSOLVER_STATUS_INVALID_VALUE;
    *out = NULL;
    cusolverDnParams_t params = calloc(1, sizeof(*params));
    if (!params)
        return CUSOLVER_STATUS_ALLOC_FAILED;
    pthread_mutex_lock(&parameters_lock);
    params->next = parameters;
    parameters = params;
    pthread_mutex_unlock(&parameters_lock);
    *out = params;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnDestroyParams(cusolverDnParams_t params)
{
    CUSOLVER_API_GUARD;
    pthread_mutex_lock(&parameters_lock);
    cusolverDnParams_t *link = params_link(params);
    cusolverDnParams_t found = *link;
    if (found)
        *link = found->next;
    pthread_mutex_unlock(&parameters_lock);
    if (!found)
        return CUSOLVER_STATUS_INVALID_VALUE;
    free(found);
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnSetAdvOptions(
    cusolverDnParams_t params, cusolverDnFunction_t function, cusolverAlgMode_t algorithm)
{
    CUSOLVER_API_GUARD;
    if (!params || !valid_params(params) ||
        (function != CUSOLVERDN_GETRF && function != CUSOLVERDN_POTRF) ||
        (algorithm != CUSOLVER_ALG_0 && algorithm != CUSOLVER_ALG_1 &&
         algorithm != CUSOLVER_ALG_2))
        return CUSOLVER_STATUS_INVALID_VALUE;
    return algorithm == CUSOLVER_ALG_0 ? CUSOLVER_STATUS_SUCCESS : CUSOLVER_STATUS_NOT_SUPPORTED;
}

static bool kernel_path(enum solver_image image, char path[PATH_MAX])
{
    const char *override = getenv(solver_images[image].path_override);
    if (override && *override) {
        const int written = snprintf(path, PATH_MAX, "%s", override);
        return written > 0 && written < PATH_MAX && access(path, R_OK) == 0;
    }

    Dl_info info;
    if (!dladdr((const void *)(uintptr_t)cusolverDnCreate, &info) || !info.dli_fname)
        return false;
    const char *slash = strrchr(info.dli_fname, '/');
    if (!slash || slash - info.dli_fname >= PATH_MAX)
        return false;
    const char *const roots[] = {"../cuda/kernels/cusolver", "../kernels/cusolver"};
    for (size_t i = 0; i < sizeof(roots) / sizeof(roots[0]); ++i) {
        const int written = snprintf(path, PATH_MAX, "%.*s/%s/%s",
            (int)(slash - info.dli_fname), info.dli_fname, roots[i],
            solver_images[image].filename);
        if (written > 0 && written < PATH_MAX && access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static cusolverStatus_t prepare_kernels(struct solver_module *state, enum solver_image image)
{
    if (state->module)
        return CUSOLVER_STATUS_SUCCESS;
    char path[PATH_MAX];
    if (!kernel_path(image, path))
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    CUmodule module = NULL;
    CUresult result = cuModuleLoad(&module, path);
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    CUfunction functions[SOLVER_KERNEL_COUNT];
    for (size_t i = 0; i < SOLVER_KERNEL_COUNT && result == CUDA_SUCCESS; ++i) {
        functions[i] = NULL;
        if (solver_images[image].entries[i])
            result = cuModuleGetFunction(&functions[i], module, solver_images[image].entries[i]);
    }
    if (result != CUDA_SUCCESS) {
        (void)cuModuleUnload(module);
        return from_driver(result);
    }
    memcpy(state->functions, functions, sizeof(functions));
    state->module = module;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t launch(cusolverDnHandle_t handle, enum solver_image image,
                               enum solver_kernel kernel, unsigned int blocks, void *params)
{
    struct solver_module *state = &handle->images[image];
    cusolverStatus_t status = prepare_kernels(state, image);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    void *arguments[] = {params};
    return from_driver(cuLaunchKernel(state->functions[kernel], blocks, 1, 1,
                                       solver_images[image].threads, 1, 1, 0, handle->stream,
                                       arguments, NULL));
}

static size_t scalar_width(cudaDataType type)
{
    switch (type) {
    case CUDA_R_32F: return sizeof(float);
    case CUDA_R_64F: return sizeof(double);
    default: return 0;
    }
}

static size_t legacy_lu_scalar_width(cudaDataType type)
{
    switch (type) {
    case CUDA_C_32F: return sizeof(cuComplex);
    case CUDA_C_64F: return sizeof(cuDoubleComplex);
    default: return scalar_width(type);
    }
}

struct cholesky_variant {
    size_t width;
    enum solver_image image;
    enum solver_kernel factor, solve, factor_batched, solve_batched;
};

static const struct cholesky_variant *cholesky_variant(cudaDataType type)
{
    static const struct cholesky_variant variants[] = {
        [CUDA_R_32F] = {sizeof(float), CHOLESKY_IMAGE,
                        FACTOR_F32, SOLVE_F32, FACTOR_BATCH_F32, SOLVE_BATCH_F32},
        [CUDA_R_64F] = {sizeof(double), CHOLESKY_IMAGE,
                        FACTOR_F64, SOLVE_F64, FACTOR_BATCH_F64, SOLVE_BATCH_F64},
        [CUDA_C_32F] = {sizeof(cuComplex), COMPLEX_CHOLESKY_IMAGE,
                        FACTOR_C32, SOLVE_C32, FACTOR_BATCH_C32, SOLVE_BATCH_C32},
        [CUDA_C_64F] = {sizeof(cuDoubleComplex), COMPLEX_CHOLESKY_IMAGE,
                        FACTOR_C64, SOLVE_C64, FACTOR_BATCH_C64, SOLVE_BATCH_C64},
    };
    const unsigned int index = (unsigned int)type;
    if (index >= sizeof(variants) / sizeof(variants[0]) || !variants[index].width)
        return NULL;
    return &variants[index];
}

static bool device_span(const void *pointer, size_t bytes, size_t alignment)
{
    if (!bytes)
        return true;
    CUdeviceptr address = (CUdeviceptr)(uintptr_t)pointer, base;
    size_t size;
    return address && address % alignment == 0 &&
           cuMemGetAddressRange_v2(&base, &size, address) == CUDA_SUCCESS &&
           address >= base && address - base <= size && bytes <= size - (size_t)(address - base);
}

static bool matrix_span(const void *pointer, int64_t rows, int64_t columns, int64_t ld,
                        size_t width, size_t *bytes)
{
    uint64_t elements = ((uint64_t)columns - 1) * (uint64_t)ld + (uint64_t)rows;
    if (elements > SIZE_MAX / width)
        return false;
    *bytes = (size_t)elements * width;
    return device_span(pointer, *bytes, width);
}

static bool overlaps(const void *left, size_t left_bytes, const void *right, size_t right_bytes)
{
    const uintptr_t a = (uintptr_t)left, b = (uintptr_t)right;
    return left_bytes && right_bytes && (a <= b ? b - a < left_bytes : a - b < right_bytes);
}

static cusolverStatus_t write_info(cusolverDnHandle_t handle, int *info, int code)
{
    nvk_cusolver_potrf_params params = {
        .info = (uintptr_t)info, .reserved = (uint32_t)code
    };
    return launch(handle, CHOLESKY_IMAGE, FACTOR_F32, 1, &params);
}

static bool separate_info(int *info, const void *first, const void *second,
                          const void *third)
{
    /* An invalid shape may not have a representable span. Keep the
     * error write inside a separate device allocation in that case. */
    CUdeviceptr base;
    size_t size;
    return device_span(info, sizeof(*info), _Alignof(int)) &&
           cuMemGetAddressRange_v2(&base, &size, (uintptr_t)info) == CUDA_SUCCESS &&
           !overlaps((void *)(uintptr_t)base, size, first, 1) &&
           !overlaps((void *)(uintptr_t)base, size, second, 1) &&
           !overlaps((void *)(uintptr_t)base, size, third, 1);
}

static cusolverStatus_t invalid_argument(cusolverDnHandle_t handle, int *info,
                                         int position, const void *a, const void *b,
                                         const void *workspace)
{
    if (separate_info(info, a, b, workspace))
        (void)write_info(handle, info, -position);
    return CUSOLVER_STATUS_INVALID_VALUE;
}

static bool valid_uplo(cublasFillMode_t uplo)
{
    return uplo == CUBLAS_FILL_MODE_LOWER || uplo == CUBLAS_FILL_MODE_UPPER;
}

static int factor_shape_error(cublasFillMode_t uplo, int64_t n, int64_t lda, bool generic)
{
    if (!valid_uplo(uplo))
        return generic ? 2 : 1;
    if (n < 0)
        return generic ? 3 : 2;
    if (lda < (n ? n : 1))
        return generic ? 6 : 4;
    return 0;
}

static int solve_shape_error(cublasFillMode_t uplo, int64_t n, int64_t nrhs,
                            int64_t lda, int64_t ldb, bool generic)
{
    if (!valid_uplo(uplo))
        return generic ? 2 : 1;
    if (n < 0)
        return generic ? 3 : 2;
    if (nrhs < 0)
        return generic ? 4 : 3;
    if (lda < (n ? n : 1))
        return generic ? 7 : 5;
    if (ldb < (n ? n : 1))
        return generic ? 10 : 7;
    return 0;
}

static cusolverStatus_t factor_buffer_size(cusolverDnHandle_t handle, cublasFillMode_t uplo,
                                            int64_t n, int64_t lda)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (factor_shape_error(uplo, n, lda, false))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (n > INT_MAX || lda > UINT32_MAX)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t factor(cusolverDnHandle_t handle, cublasFillMode_t uplo,
                               int64_t n, void *a, int64_t lda, cudaDataType type,
                               cudaDataType compute_type, void *workspace, size_t bytes,
                               bool generic, int *info)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    const int argument = factor_shape_error(uplo, n, lda, generic);
    if (argument)
        return invalid_argument(handle, info, argument, a, NULL, workspace);
    const struct cholesky_variant *variant = cholesky_variant(type);
    if (!variant || type != compute_type || n > INT_MAX || lda > UINT32_MAX)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    const size_t width = variant->width;
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;
    size_t matrix_bytes = 0;
    if (n && !matrix_span(a, n, n, lda, width, &matrix_bytes))
        return invalid_argument(handle, info, generic ? 5 : 3, a, NULL, workspace);
    if (!device_span(workspace, bytes, generic ? 1 : width))
        return invalid_argument(handle, info, generic ? 8 : 5, a, NULL, workspace);
    if (overlaps(a, matrix_bytes, info, sizeof(*info)) ||
        overlaps(workspace, bytes, info, sizeof(*info)))
        return CUSOLVER_STATUS_INVALID_VALUE;

    nvk_cusolver_potrf_params params = {
        .a = (uintptr_t)a, .info = (uintptr_t)info,
        .n = (uint32_t)n, .lda = (uint32_t)lda, .upper = uplo == CUBLAS_FILL_MODE_UPPER
    };
    return launch(handle, variant->image, variant->factor, 1, &params);
}

static cusolverStatus_t solve(cusolverDnHandle_t handle, cublasFillMode_t uplo, int64_t n,
                              int64_t nrhs, const void *a, int64_t lda, void *b, int64_t ldb,
                              cudaDataType type, cudaDataType type_b, bool generic, int *info)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    const int argument = solve_shape_error(uplo, n, nrhs, lda, ldb, generic);
    if (argument)
        return invalid_argument(handle, info, argument, a, b, NULL);
    const struct cholesky_variant *variant = cholesky_variant(type);
    if (!variant || type != type_b || n > INT_MAX || nrhs > UINT32_MAX ||
        lda > UINT32_MAX || ldb > UINT32_MAX)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    const size_t width = variant->width;
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (!n || !nrhs)
        return write_info(handle, info, 0);

    size_t a_bytes, b_bytes;
    if (!matrix_span(a, n, n, lda, width, &a_bytes))
        return invalid_argument(handle, info, generic ? 6 : 4, a, b, NULL);
    if (!matrix_span(b, n, nrhs, ldb, width, &b_bytes))
        return invalid_argument(handle, info, generic ? 9 : 6, a, b, NULL);
    if (overlaps(a, a_bytes, b, b_bytes) || overlaps(info, sizeof(*info), a, a_bytes) ||
        overlaps(info, sizeof(*info), b, b_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;
    nvk_cusolver_potrs_params params = {
        .a = (uintptr_t)a, .b = (uintptr_t)b, .info = (uintptr_t)info,
        .n = (uint32_t)n, .lda = (uint32_t)lda, .ldb = (uint32_t)ldb,
        .nrhs = (uint32_t)nrhs, .upper = uplo == CUBLAS_FILL_MODE_UPPER
    };
    const unsigned int blocks = ((uint32_t)nrhs - 1) / NVK_CUSOLVER_CHOLESKY_THREADS + 1;
    return launch(handle, variant->image, variant->solve, blocks, &params);
}

static bool batch_storage_bytes(int batch_size, size_t element_size, size_t *bytes)
{
    if (batch_size < 0 || !element_size ||
        (size_t)batch_size > SIZE_MAX / element_size)
        return false;
    *bytes = (size_t)batch_size * element_size;
    return true;
}

static bool device_pointer_array(const void *array, size_t bytes)
{
    return device_span(array, bytes, _Alignof(void *));
}

static bool safe_batched_info_write(cusolverDnHandle_t handle, int *info,
                                    int code, const void *a_array,
                                    size_t a_array_bytes, const void *b_array,
                                    size_t b_array_bytes)
{
    if (!device_span(info, sizeof(*info), _Alignof(int)) ||
        overlaps(info, sizeof(*info), a_array, a_array_bytes) ||
        overlaps(info, sizeof(*info), b_array, b_array_bytes))
        return false;
    return write_info(handle, info, code) == CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t batched_invalid_argument(
    cusolverDnHandle_t handle, int *info, int position, const void *a_array,
    size_t a_array_bytes, const void *b_array, size_t b_array_bytes)
{
    (void)safe_batched_info_write(handle, info, -position, a_array,
                                  a_array_bytes, b_array, b_array_bytes);
    return CUSOLVER_STATUS_INVALID_VALUE;
}

static cusolverStatus_t factor_batched(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n,
    const void *a_array, int lda, int *info_array, int batch_size,
    cudaDataType type)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;

    size_t a_array_bytes = 0;
    if (!batch_storage_bytes(batch_size > 0 ? batch_size : 0,
                             sizeof(void *), &a_array_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (!valid_uplo(uplo))
        return batched_invalid_argument(handle, info_array, 1, a_array,
                                        a_array_bytes, NULL, 0);
    if (n < 0)
        return batched_invalid_argument(handle, info_array, 2, a_array,
                                        a_array_bytes, NULL, 0);
    if (!a_array)
        return batched_invalid_argument(handle, info_array, 3, NULL, 0,
                                        NULL, 0);
    if (lda < (n ? n : 1))
        return batched_invalid_argument(handle, info_array, 4, a_array,
                                        a_array_bytes, NULL, 0);
    if (!info_array)
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (batch_size < 1)
        return batched_invalid_argument(handle, info_array, 6, a_array,
                                        a_array_bytes, NULL, 0);

    size_t info_bytes;
    if (!batch_storage_bytes(batch_size, sizeof(*info_array), &info_bytes))
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (!device_pointer_array(a_array, a_array_bytes))
        return batched_invalid_argument(handle, info_array, 3, a_array,
                                        a_array_bytes, NULL, 0);
    if (!device_span(info_array, info_bytes, _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (overlaps(a_array, a_array_bytes, info_array, info_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;

    const struct cholesky_variant *variant = cholesky_variant(type);
    if (!variant)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    nvk_cusolver_potrf_batched_params params = {
        .a_array = (uintptr_t)a_array,
        .info_array = (uintptr_t)info_array,
        .n = (uint32_t)n,
        .lda = (uint32_t)lda,
        .batch_size = (uint32_t)batch_size,
        .upper = uplo == CUBLAS_FILL_MODE_UPPER
    };
    return launch(handle, variant->image, variant->factor_batched,
                  (unsigned int)batch_size, &params);
}

static cusolverStatus_t solve_batched(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, int nrhs,
    const void *a_array, int lda, const void *b_array, int ldb, int *info,
    int batch_size, cudaDataType type)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;

    size_t a_array_bytes = 0, b_array_bytes = 0;
    if (!batch_storage_bytes(batch_size > 0 ? batch_size : 0,
                             sizeof(void *), &a_array_bytes) ||
        !batch_storage_bytes(batch_size > 0 ? batch_size : 0,
                             sizeof(void *), &b_array_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (!valid_uplo(uplo))
        return batched_invalid_argument(handle, info, 1, a_array,
                                        a_array_bytes, b_array, b_array_bytes);
    if (n < 0)
        return batched_invalid_argument(handle, info, 2, a_array,
                                        a_array_bytes, b_array, b_array_bytes);
    if (nrhs != 1)
        return batched_invalid_argument(handle, info, 3, a_array,
                                        a_array_bytes, b_array, b_array_bytes);
    if (batch_size > 0 && !a_array)
        return batched_invalid_argument(handle, info, 4, NULL, 0,
                                        b_array, b_array_bytes);
    if (lda < (n ? n : 1))
        return batched_invalid_argument(handle, info, 5, a_array,
                                        a_array_bytes, b_array, b_array_bytes);
    if (batch_size > 0 && !b_array)
        return batched_invalid_argument(handle, info, 6, a_array,
                                        a_array_bytes, NULL, 0);
    if (ldb < (n ? n : 1))
        return batched_invalid_argument(handle, info, 7, a_array,
                                        a_array_bytes, b_array, b_array_bytes);
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (batch_size < 0)
        return batched_invalid_argument(handle, info, 9, a_array,
                                        a_array_bytes, b_array, b_array_bytes);
    if (batch_size > 0 && !device_pointer_array(a_array, a_array_bytes))
        return batched_invalid_argument(handle, info, 4, a_array,
                                        a_array_bytes, b_array, b_array_bytes);
    if (batch_size > 0 && !device_pointer_array(b_array, b_array_bytes))
        return batched_invalid_argument(handle, info, 6, a_array,
                                        a_array_bytes, b_array, b_array_bytes);
    if (overlaps(info, sizeof(*info), a_array, a_array_bytes) ||
        overlaps(info, sizeof(*info), b_array, b_array_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (batch_size == 0 || n == 0)
        return write_info(handle, info, 0);

    const struct cholesky_variant *variant = cholesky_variant(type);
    if (!variant)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    nvk_cusolver_potrs_batched_params params = {
        .a_array = (uintptr_t)a_array,
        .b_array = (uintptr_t)b_array,
        .info = (uintptr_t)info,
        .n = (uint32_t)n,
        .lda = (uint32_t)lda,
        .ldb = (uint32_t)ldb,
        .nrhs = (uint32_t)nrhs,
        .batch_size = (uint32_t)batch_size,
        .upper = uplo == CUBLAS_FILL_MODE_UPPER
    };
    return launch(handle, variant->image, variant->solve_batched,
                  (unsigned int)batch_size, &params);
}

#define DEFINE_CHOLESKY(prefix, scalar, type) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##potrf_bufferSize( \
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, scalar *a, int lda, int *lwork) \
{ \
    CUSOLVER_API_GUARD; \
    (void)a; \
    if (!lwork) \
        return CUSOLVER_STATUS_INVALID_VALUE; \
    cusolverStatus_t status = factor_buffer_size(handle, uplo, n, lda); \
    if (status == CUSOLVER_STATUS_SUCCESS) \
        *lwork = 0; \
    return status; \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##potrf( \
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, scalar *a, int lda, \
    scalar *workspace, int lwork, int *info) \
{ \
    CUSOLVER_API_GUARD; \
    if (lwork < 0) { \
        cusolverStatus_t status = validate_handle(handle); \
        if (status != CUSOLVER_STATUS_SUCCESS) \
            return status; \
        int argument = factor_shape_error(uplo, n, lda, false); \
        return invalid_argument(handle, info, argument ? argument : 6, a, NULL, workspace); \
    } \
    return factor(handle, uplo, n, a, lda, type, type, workspace, \
                  (size_t)lwork * sizeof(scalar), false, info); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##potrs( \
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, int nrhs, \
    const scalar *a, int lda, scalar *b, int ldb, int *info) \
{ \
    CUSOLVER_API_GUARD; \
    return solve(handle, uplo, n, nrhs, a, lda, b, ldb, type, type, false, info); \
}

DEFINE_CHOLESKY(S, float, CUDA_R_32F)
DEFINE_CHOLESKY(D, double, CUDA_R_64F)
DEFINE_CHOLESKY(C, cuComplex, CUDA_C_32F)
DEFINE_CHOLESKY(Z, cuDoubleComplex, CUDA_C_64F)
#undef DEFINE_CHOLESKY

#define DEFINE_CHOLESKY_BATCHED(prefix, scalar, type) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##potrfBatched( \
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, \
    scalar *a_array[], int lda, int *info_array, int batch_size) \
{ \
    CUSOLVER_API_GUARD; \
    return factor_batched(handle, uplo, n, (const void *)a_array, lda, \
                          info_array, batch_size, type); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##potrsBatched( \
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, int nrhs, \
    scalar *a_array[], int lda, scalar *b_array[], int ldb, int *info, \
    int batch_size) \
{ \
    CUSOLVER_API_GUARD; \
    return solve_batched(handle, uplo, n, nrhs, (const void *)a_array, lda, \
                         (const void *)b_array, ldb, info, batch_size, type); \
}

DEFINE_CHOLESKY_BATCHED(S, float, CUDA_R_32F)
DEFINE_CHOLESKY_BATCHED(D, double, CUDA_R_64F)
DEFINE_CHOLESKY_BATCHED(C, cuComplex, CUDA_C_32F)
DEFINE_CHOLESKY_BATCHED(Z, cuDoubleComplex, CUDA_C_64F)
#undef DEFINE_CHOLESKY_BATCHED

static bool potri_workspace_elements(int n, size_t *elements)
{
    if (n < 0 || (n && (size_t)n > (size_t)INT_MAX / (size_t)n))
        return false;
    *elements = (size_t)n * (size_t)n;
    return true;
}

static cusolverStatus_t potri_buffer_size(cusolverDnHandle_t handle,
                                          cublasFillMode_t uplo, int n,
                                          int lda, int *lwork)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (factor_shape_error(uplo, n, lda, false))
        return CUSOLVER_STATUS_INVALID_VALUE;
    size_t elements;
    if (!potri_workspace_elements(n, &elements))
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    *lwork = (int)elements;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t potri(cusolverDnHandle_t handle, cublasFillMode_t uplo,
                              int n, void *a, int lda, void *workspace,
                              int lwork, cudaDataType type, int *info)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    const int argument = factor_shape_error(uplo, n, lda, false);
    if (argument)
        return invalid_argument(handle, info, argument, a, NULL, workspace);
    const size_t width = scalar_width(type);
    if (!width)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    size_t required_elements;
    if (!potri_workspace_elements(n, &required_elements))
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (lwork < 0 || (size_t)lwork < required_elements)
        return invalid_argument(handle, info, 6, a, NULL, workspace);
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;

    size_t a_bytes = 0;
    if (n && !matrix_span(a, n, n, lda, width, &a_bytes))
        return invalid_argument(handle, info, 3, a, NULL, workspace);
    const size_t workspace_bytes = (size_t)lwork * width;
    if (!device_span(workspace, workspace_bytes, width))
        return invalid_argument(handle, info, 5, a, NULL, workspace);
    if (overlaps(a, a_bytes, workspace, workspace_bytes) ||
        overlaps(info, sizeof(*info), a, a_bytes) ||
        overlaps(info, sizeof(*info), workspace, workspace_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;

    nvk_cusolver_potri_params params = {
        .a = (uintptr_t)a,
        .workspace = (uintptr_t)workspace,
        .info = (uintptr_t)info,
        .n = (uint32_t)n,
        .lda = (uint32_t)lda,
        .uplo = (uint32_t)(uplo == CUBLAS_FILL_MODE_UPPER)
    };
    return launch(handle, POTRI_IMAGE,
                  type == CUDA_R_32F ? POTRI_F32 : POTRI_F64,
                  1, &params);
}

#define DEFINE_REAL_POTRI(prefix, scalar, type) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##potri_bufferSize( \
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, \
    scalar *a, int lda, int *lwork) \
{ \
    CUSOLVER_API_GUARD; \
    (void)a; \
    if (!lwork) \
        return CUSOLVER_STATUS_INVALID_VALUE; \
    return potri_buffer_size(handle, uplo, n, lda, lwork); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##potri( \
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, \
    scalar *a, int lda, scalar *workspace, int lwork, int *info) \
{ \
    CUSOLVER_API_GUARD; \
    return potri(handle, uplo, n, a, lda, workspace, lwork, type, info); \
}

DEFINE_REAL_POTRI(S, float, CUDA_R_32F)
DEFINE_REAL_POTRI(D, double, CUDA_R_64F)
#undef DEFINE_REAL_POTRI

static size_t sytrf_scalar_width(cudaDataType type)
{
    switch (type) {
    case CUDA_R_32F: return sizeof(float);
    case CUDA_R_64F: return sizeof(double);
    case CUDA_C_32F: return sizeof(cuComplex);
    case CUDA_C_64F: return sizeof(cuDoubleComplex);
    default: return 0;
    }
}

static cusolverStatus_t sytrf_write_info(cusolverDnHandle_t handle, int *info, int code)
{
    CUresult result = cuStreamSynchronize(handle->stream);
    if (result != CUDA_SUCCESS)
        return from_driver(result);
    return from_driver(cuMemcpyHtoD_v2((CUdeviceptr)(uintptr_t)info, &code, sizeof(code)));
}

static cusolverStatus_t sytrf_invalid_argument(cusolverDnHandle_t handle, int *info,
                                                int position, const void *a,
                                                const void *b, const void *workspace)
{
    if (separate_info(info, a, b, workspace))
        (void)sytrf_write_info(handle, info, -position);
    return CUSOLVER_STATUS_INVALID_VALUE;
}

static bool separate_info_from_extra(int *info, const void *extra)
{
    if (!extra)
        return true;
    CUdeviceptr base;
    size_t size;
    return device_span(info, sizeof(*info), _Alignof(int)) &&
           cuMemGetAddressRange_v2(&base, &size, (uintptr_t)info) == CUDA_SUCCESS &&
           !overlaps((void *)(uintptr_t)base, size, extra, 1);
}

static cusolverStatus_t xsytrs_invalid_argument(cusolverDnHandle_t handle, int *info,
                                                 int position, const void *a,
                                                 const void *pivots, const void *b,
                                                 const void *workspace)
{
    if (separate_info(info, a, pivots, b) &&
        separate_info_from_extra(info, workspace))
        (void)sytrf_write_info(handle, info, -position);
    return CUSOLVER_STATUS_INVALID_VALUE;
}

static cusolverStatus_t sytrf_buffer_size(cusolverDnHandle_t handle, int n,
                                          int lda, int *lwork, cudaDataType type)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (!lwork || n < 0 || lda < (n ? n : 1))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (!sytrf_scalar_width(type))
        return CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
    *lwork = n ? n : 1;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t sytrf_factor(cusolverDnHandle_t handle, cublasFillMode_t uplo,
                                     int n, void *a, int lda, int *dev_ipiv, void *work,
                                     int lwork, int *dev_info, cudaDataType type)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    const int argument = factor_shape_error(uplo, n, lda, false);
    if (argument)
        return sytrf_invalid_argument(handle, dev_info, argument, a, dev_ipiv, work);
    const size_t width = sytrf_scalar_width(type);
    if (!width)
        return CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
    if (!device_span(dev_info, sizeof(*dev_info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (lwork < 0)
        return sytrf_invalid_argument(handle, dev_info, 7, a, dev_ipiv, work);
    if (!n)
        return sytrf_write_info(handle, dev_info, 0);

    const int required_lwork = n ? n : 1;
    if (lwork < required_lwork)
        return sytrf_invalid_argument(handle, dev_info, 7, a, dev_ipiv, work);
    if ((size_t)lwork > SIZE_MAX / width)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    const size_t work_bytes = (size_t)lwork * width;
    size_t a_bytes;
    if (!matrix_span(a, n, n, lda, width, &a_bytes))
        return sytrf_invalid_argument(handle, dev_info, 3, a, dev_ipiv, work);
    if (!device_span(work, work_bytes, width))
        return sytrf_invalid_argument(handle, dev_info, 6, a, dev_ipiv, work);
    size_t pivot_bytes = 0;
    if (dev_ipiv) {
        if ((size_t)n > SIZE_MAX / sizeof(*dev_ipiv))
            return CUSOLVER_STATUS_NOT_SUPPORTED;
        pivot_bytes = (size_t)n * sizeof(*dev_ipiv);
        if (!device_span(dev_ipiv, pivot_bytes, _Alignof(int)))
            return sytrf_invalid_argument(handle, dev_info, 5, a, dev_ipiv, work);
    }
    if (overlaps(a, a_bytes, work, work_bytes) ||
        overlaps(a, a_bytes, dev_ipiv, pivot_bytes) ||
        overlaps(work, work_bytes, dev_ipiv, pivot_bytes) ||
        overlaps(dev_info, sizeof(*dev_info), a, a_bytes) ||
        overlaps(dev_info, sizeof(*dev_info), work, work_bytes) ||
        overlaps(dev_info, sizeof(*dev_info), dev_ipiv, pivot_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;

    enum solver_kernel kernel;
    switch (type) {
    case CUDA_R_32F: kernel = SYTRF_S32; break;
    case CUDA_R_64F: kernel = SYTRF_S64; break;
    case CUDA_C_32F: kernel = SYTRF_C32; break;
    case CUDA_C_64F: kernel = SYTRF_C64; break;
    default: return CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
    }
    nvk_cusolver_sytrf_params launch_params = {
        .a = (uintptr_t)a,
        .ipiv = (uintptr_t)dev_ipiv,
        .info = (uintptr_t)dev_info,
        .n = (uint32_t)n,
        .lda = (uint32_t)lda,
        .upper = uplo == CUBLAS_FILL_MODE_UPPER,
        .pivoted = dev_ipiv != NULL
    };
    return launch(handle, SYTRF_IMAGE, kernel, 1, &launch_params);
}

#define DEFINE_SYTRF(prefix, scalar, type) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##sytrf_bufferSize( \
    cusolverDnHandle_t handle, int n, scalar *a, int lda, int *lwork) \
{ \
    CUSOLVER_API_GUARD; \
    (void)a; \
    return sytrf_buffer_size(handle, n, lda, lwork, type); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##sytrf( \
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int n, scalar *a, int lda, \
    int *dev_ipiv, scalar *work, int lwork, int *dev_info) \
{ \
    CUSOLVER_API_GUARD; \
    return sytrf_factor(handle, uplo, n, a, lda, dev_ipiv, work, lwork, dev_info, type); \
}

DEFINE_SYTRF(S, float, CUDA_R_32F)
DEFINE_SYTRF(D, double, CUDA_R_64F)
DEFINE_SYTRF(C, cuComplex, CUDA_C_32F)
DEFINE_SYTRF(Z, cuDoubleComplex, CUDA_C_64F)
#undef DEFINE_SYTRF

static int xsytrs_shape_error(cublasFillMode_t uplo, int64_t n, int64_t nrhs,
                              int64_t lda, int64_t ldb)
{
    if (!valid_uplo(uplo)) return 1;
    if (n < 0) return 2;
    if (nrhs < 0) return 3;
    if (lda < (n ? n : 1)) return 6;
    if (ldb < (n ? n : 1)) return 10;
    return 0;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXsytrs_bufferSize(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int64_t n, int64_t nrhs,
    cudaDataType data_type_a, const void *a, int64_t lda, const int64_t *dev_ipiv,
    cudaDataType data_type_b, void *b, int64_t ldb,
    size_t *device_workspace_bytes, size_t *host_workspace_bytes)
{
    CUSOLVER_API_GUARD;
    (void)a; (void)dev_ipiv; (void)b;
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (!device_workspace_bytes || !host_workspace_bytes)
        return CUSOLVER_STATUS_INVALID_VALUE;
    const int argument = xsytrs_shape_error(uplo, n, nrhs, lda, ldb);
    if (argument)
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (data_type_a != data_type_b || !sytrf_scalar_width(data_type_a))
        return CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
    if (n > INT_MAX || nrhs > INT_MAX || lda > INT_MAX || ldb > INT_MAX)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    *device_workspace_bytes = 0;
    *host_workspace_bytes = 0;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXsytrs(
    cusolverDnHandle_t handle, cublasFillMode_t uplo, int64_t n, int64_t nrhs,
    cudaDataType data_type_a, const void *a, int64_t lda, const int64_t *dev_ipiv,
    cudaDataType data_type_b, void *b, int64_t ldb,
    void *device_workspace, size_t device_workspace_bytes,
    void *host_workspace, size_t host_workspace_bytes, int *dev_info)
{
    CUSOLVER_API_GUARD;
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    const int argument = xsytrs_shape_error(uplo, n, nrhs, lda, ldb);
    if (argument)
        return xsytrs_invalid_argument(handle, dev_info, argument, a, dev_ipiv, b,
                                       device_workspace);
    if (data_type_a != data_type_b || !sytrf_scalar_width(data_type_a))
        return CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
    if (n > INT_MAX || nrhs > INT_MAX || lda > INT_MAX || ldb > INT_MAX)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (device_workspace_bytes && !device_workspace)
        return xsytrs_invalid_argument(handle, dev_info, 11, a, dev_ipiv, b,
                                       device_workspace);
    if (host_workspace_bytes && !host_workspace)
        return xsytrs_invalid_argument(handle, dev_info, 13, a, dev_ipiv, b,
                                       device_workspace);
    if (!device_span(dev_info, sizeof(*dev_info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (!n || !nrhs)
        return sytrf_write_info(handle, dev_info, 0);

    const size_t width = sytrf_scalar_width(data_type_a);
    size_t a_bytes, b_bytes;
    if (!matrix_span(a, n, n, lda, width, &a_bytes))
        return xsytrs_invalid_argument(handle, dev_info, 5, a, dev_ipiv, b,
                                       device_workspace);
    if (!matrix_span(b, n, nrhs, ldb, width, &b_bytes))
        return xsytrs_invalid_argument(handle, dev_info, 9, a, dev_ipiv, b,
                                       device_workspace);
    size_t pivot_bytes = 0;
    if (dev_ipiv) {
        if ((size_t)n > SIZE_MAX / sizeof(*dev_ipiv))
            return CUSOLVER_STATUS_NOT_SUPPORTED;
        pivot_bytes = (size_t)n * sizeof(*dev_ipiv);
        if (!device_span(dev_ipiv, pivot_bytes, _Alignof(int64_t)))
            return xsytrs_invalid_argument(handle, dev_info, 7, a, dev_ipiv, b,
                                           device_workspace);
    }
    if (device_workspace_bytes &&
        !device_span(device_workspace, device_workspace_bytes, 1))
        return xsytrs_invalid_argument(handle, dev_info, 11, a, dev_ipiv, b,
                                       device_workspace);
    if (overlaps(a, a_bytes, b, b_bytes) ||
        overlaps(a, a_bytes, dev_ipiv, pivot_bytes) ||
        overlaps(b, b_bytes, dev_ipiv, pivot_bytes) ||
        overlaps(a, a_bytes, device_workspace, device_workspace_bytes) ||
        overlaps(b, b_bytes, device_workspace, device_workspace_bytes) ||
        overlaps(dev_ipiv, pivot_bytes, device_workspace, device_workspace_bytes) ||
        overlaps(dev_info, sizeof(*dev_info), a, a_bytes) ||
        overlaps(dev_info, sizeof(*dev_info), b, b_bytes) ||
        overlaps(dev_info, sizeof(*dev_info), dev_ipiv, pivot_bytes) ||
        overlaps(dev_info, sizeof(*dev_info), device_workspace, device_workspace_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;

    enum solver_kernel kernel;
    switch (data_type_a) {
    case CUDA_R_32F: kernel = SYTRS_S32; break;
    case CUDA_R_64F: kernel = SYTRS_S64; break;
    case CUDA_C_32F: kernel = SYTRS_C32; break;
    case CUDA_C_64F: kernel = SYTRS_C64; break;
    default: return CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
    }
    nvk_cusolver_sytrs_params launch_params = {
        .a = (uintptr_t)a,
        .b = (uintptr_t)b,
        .ipiv = (uintptr_t)dev_ipiv,
        .info = (uintptr_t)dev_info,
        .n = (uint32_t)n,
        .nrhs = (uint32_t)nrhs,
        .lda = (uint32_t)lda,
        .ldb = (uint32_t)ldb,
        .upper = uplo == CUBLAS_FILL_MODE_UPPER
    };
    const unsigned int blocks = ((uint32_t)nrhs - 1) /
        NVK_CUSOLVER_SYTRS_THREADS + 1;
    return launch(handle, SYTRS_IMAGE, kernel, blocks, &launch_params);
}

static bool eigen_workspace_elements(int64_t n, cusolverEigMode_t jobz,
                                     size_t *elements)
{
    if (n < 0 || (jobz != CUSOLVER_EIG_MODE_NOVECTOR &&
                  jobz != CUSOLVER_EIG_MODE_VECTOR))
        return false;
    if (jobz == CUSOLVER_EIG_MODE_VECTOR && n) {
        if ((size_t)n > SIZE_MAX / (size_t)n)
            return false;
        *elements = (size_t)n * (size_t)n;
    } else {
        *elements = 1;
    }
    return *elements <= INT_MAX;
}

static cusolverStatus_t eigen_buffer_size(cusolverDnHandle_t handle,
                                           cusolverEigMode_t jobz,
                                           cublasFillMode_t uplo, int64_t n,
                                           int64_t lda, int *lwork)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (!lwork || (jobz != CUSOLVER_EIG_MODE_NOVECTOR &&
                   jobz != CUSOLVER_EIG_MODE_VECTOR) ||
        !valid_uplo(uplo) || n < 0 || n > 32768 || lda < (n ? n : 1))
        return CUSOLVER_STATUS_INVALID_VALUE;
    size_t elements;
    if ((uint64_t)lda > UINT32_MAX ||
        !eigen_workspace_elements(n, jobz, &elements))
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    *lwork = (int)elements;
    return CUSOLVER_STATUS_SUCCESS;
}

struct eigen_argument_positions {
    int jobz, uplo, n, matrix, lda, eigenvalues, workspace, workspace_size;
};

static const struct eigen_argument_positions legacy_eigen_arguments = {
    .jobz = 1, .uplo = 2, .n = 3, .matrix = 4, .lda = 5,
    .eigenvalues = 6, .workspace = 7, .workspace_size = 8
};
static const struct eigen_argument_positions generic_eigen_arguments = {
    .jobz = 2, .uplo = 3, .n = 4, .matrix = 6, .lda = 7,
    .eigenvalues = 9, .workspace = 11, .workspace_size = 12
};

static cusolverStatus_t eigen_solve(cusolverDnHandle_t handle,
                                    cusolverEigMode_t jobz,
                                    cublasFillMode_t uplo, int64_t n, void *a,
                                    int64_t lda, void *w, void *work,
                                    size_t work_bytes, size_t a_width,
                                    size_t w_width, enum solver_kernel kernel,
                                    const struct eigen_argument_positions *args,
                                    int *info)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (jobz != CUSOLVER_EIG_MODE_NOVECTOR &&
        jobz != CUSOLVER_EIG_MODE_VECTOR)
        return invalid_argument(handle, info, args->jobz, a, w, work);
    if (!valid_uplo(uplo))
        return invalid_argument(handle, info, args->uplo, a, w, work);
    if (n < 0 || n > 32768)
        return invalid_argument(handle, info, args->n, a, w, work);
    if (lda < (n ? n : 1))
        return invalid_argument(handle, info, args->lda, a, w, work);

    size_t required_elements;
    if ((uint64_t)lda > UINT32_MAX || !a_width || !w_width ||
        !eigen_workspace_elements(n, jobz, &required_elements) ||
        required_elements > SIZE_MAX / a_width)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (work_bytes < required_elements * a_width)
        return invalid_argument(handle, info, args->workspace_size, a, w, work);
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;

    size_t a_bytes = 0;
    if (n && !matrix_span(a, n, n, lda, a_width, &a_bytes))
        return invalid_argument(handle, info, args->matrix, a, w, work);
    if ((size_t)n > SIZE_MAX / w_width)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    const size_t w_bytes = (size_t)n * w_width;
    if (!device_span(w, w_bytes, w_width))
        return invalid_argument(handle, info, args->eigenvalues, a, w, work);
    if (!device_span(work, work_bytes, a_width))
        return invalid_argument(handle, info, args->workspace, a, w, work);

    if (overlaps(a, a_bytes, w, w_bytes) ||
        overlaps(a, a_bytes, work, work_bytes) ||
        overlaps(w, w_bytes, work, work_bytes) ||
        overlaps(info, sizeof(*info), a, a_bytes) ||
        overlaps(info, sizeof(*info), w, w_bytes) ||
        overlaps(info, sizeof(*info), work, work_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;

    nvk_cusolver_eigen_params params = {
        .a = (uintptr_t)a,
        .w = (uintptr_t)w,
        .work = (uintptr_t)work,
        .info = (uintptr_t)info,
        .n = (uint32_t)n,
        .lda = (uint32_t)lda,
        .uplo = uplo == CUBLAS_FILL_MODE_UPPER,
        .jobz = jobz == CUSOLVER_EIG_MODE_VECTOR
    };
    return launch(handle, EIGEN_IMAGE, kernel, 1, &params);
}

#define DEFINE_EIGEN(prefix, scalar, real_scalar, scalar_width, real_width, kernel) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##_bufferSize( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, \
    int n, const scalar *a, int lda, const real_scalar *w, int *lwork) \
{ \
    CUSOLVER_API_GUARD; \
    (void)a; \
    (void)w; \
    return eigen_buffer_size(handle, jobz, uplo, n, lda, lwork); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, \
    int n, scalar *a, int lda, real_scalar *w, scalar *work, int lwork, \
    int *info) \
{ \
    CUSOLVER_API_GUARD; \
    const size_t work_bytes = lwork < 0 ? 0 : (size_t)lwork * scalar_width; \
    return eigen_solve(handle, jobz, uplo, n, a, lda, w, work, work_bytes, \
                       scalar_width, real_width, kernel, \
                       &legacy_eigen_arguments, info); \
}

DEFINE_EIGEN(Ssyevd, float, float, sizeof(float), sizeof(float), EIGEN_S32)
DEFINE_EIGEN(Dsyevd, double, double, sizeof(double), sizeof(double), EIGEN_S64)
DEFINE_EIGEN(Cheevd, cuComplex, float, sizeof(cuComplex), sizeof(float), EIGEN_C32)
DEFINE_EIGEN(Zheevd, cuDoubleComplex, double, sizeof(cuDoubleComplex),
             sizeof(double), EIGEN_C64)
#undef DEFINE_EIGEN

struct eigen_type_variant {
    cudaDataType matrix_type;
    cudaDataType eigenvalue_type;
    size_t matrix_width;
    size_t eigenvalue_width;
    enum solver_kernel kernel;
};

static const struct eigen_type_variant *generic_eigen_variant(
    cudaDataType matrix_type, cudaDataType eigenvalue_type, cudaDataType compute_type)
{
    static const struct eigen_type_variant variants[] = {
        {CUDA_R_32F, CUDA_R_32F, sizeof(float), sizeof(float), EIGEN_S32},
        {CUDA_R_64F, CUDA_R_64F, sizeof(double), sizeof(double), EIGEN_S64},
        {CUDA_C_32F, CUDA_R_32F, sizeof(cuComplex), sizeof(float), EIGEN_C32},
        {CUDA_C_64F, CUDA_R_64F, sizeof(cuDoubleComplex), sizeof(double), EIGEN_C64},
    };

    if (compute_type != matrix_type)
        return NULL;
    for (size_t i = 0; i < sizeof(variants) / sizeof(variants[0]); ++i) {
        if (matrix_type == variants[i].matrix_type &&
            eigenvalue_type == variants[i].eigenvalue_type)
            return &variants[i];
    }
    return NULL;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXsyevd_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cusolverEigMode_t jobz,
    cublasFillMode_t uplo, int64_t n, cudaDataType matrix_type, const void *a,
    int64_t lda, cudaDataType eigenvalue_type, const void *w,
    cudaDataType compute_type, size_t *device_workspace_bytes,
    size_t *host_workspace_bytes)
{
    CUSOLVER_API_GUARD;
    (void)a;
    (void)w;
    if (!device_workspace_bytes || !host_workspace_bytes || !valid_params(params))
        return CUSOLVER_STATUS_INVALID_VALUE;
    int workspace_elements;
    cusolverStatus_t status = eigen_buffer_size(handle, jobz, uplo, n, lda,
                                                &workspace_elements);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    const struct eigen_type_variant *variant = generic_eigen_variant(
        matrix_type, eigenvalue_type, compute_type);
    if (!variant || (size_t)workspace_elements > SIZE_MAX / variant->matrix_width)
        return CUSOLVER_STATUS_NOT_SUPPORTED;

    *device_workspace_bytes = (size_t)workspace_elements * variant->matrix_width;
    *host_workspace_bytes = 0;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXsyevd(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cusolverEigMode_t jobz,
    cublasFillMode_t uplo, int64_t n, cudaDataType matrix_type, void *a,
    int64_t lda, cudaDataType eigenvalue_type, void *w, cudaDataType compute_type,
    void *device_workspace, size_t device_workspace_bytes,
    void *host_workspace, size_t host_workspace_bytes, int *info)
{
    CUSOLVER_API_GUARD;
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (!valid_params(params))
        return invalid_argument(handle, info, 1, a, w, device_workspace);
    if (host_workspace_bytes && !host_workspace)
        return invalid_argument(handle, info, 13, a, w, device_workspace);

    const struct eigen_type_variant *variant = generic_eigen_variant(
        matrix_type, eigenvalue_type, compute_type);
    if (!variant)
        return CUSOLVER_STATUS_NOT_SUPPORTED;

    return eigen_solve(handle, jobz, uplo, n, a, lda, w, device_workspace,
                       device_workspace_bytes, variant->matrix_width,
                       variant->eigenvalue_width, variant->kernel,
                       &generic_eigen_arguments, info);
}

static syevjInfo_t *syevj_info_link(syevjInfo_t candidate)
{
    syevjInfo_t *link = &syevj_infos;
    while (*link && *link != candidate)
        link = &(*link)->next;
    return link;
}

static bool valid_syevj_info(syevjInfo_t info)
{
    pthread_mutex_lock(&syevj_infos_lock);
    const bool valid = *syevj_info_link(info) != NULL;
    pthread_mutex_unlock(&syevj_infos_lock);
    return valid;
}

static cusolverStatus_t ensure_syevj_outputs(cusolverDnHandle_t handle,
                                              syevjInfo_t info)
{
    CUcontext current;
    unsigned long long context_id;
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current ||
        cuCtxGetId(current, &context_id) != CUDA_SUCCESS)
        return CUSOLVER_STATUS_NOT_INITIALIZED;
    if (current != handle->context || context_id != handle->context_id)
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (info->device_context &&
        (info->device_context != current ||
         info->device_context_id != context_id))
        return CUSOLVER_STATUS_INVALID_VALUE;

    CUdeviceptr residual = info->device_residual;
    CUdeviceptr sweeps = info->device_sweeps;
    const bool allocate_residual = !residual;
    const bool allocate_sweeps = !sweeps;
    if (!residual) {
        CUresult result = cuMemAlloc_v2(&residual, sizeof(double));
        if (result != CUDA_SUCCESS)
            return from_driver(result);
    }
    if (!sweeps) {
        CUresult result = cuMemAlloc_v2(&sweeps, sizeof(int32_t));
        if (result != CUDA_SUCCESS) {
            if (!info->device_residual)
                (void)cuMemFree_v2(residual);
            return from_driver(result);
        }
    }
    if (allocate_residual) {
        const double zero = 0.0;
        CUresult result = cuMemcpyHtoD_v2(residual, &zero, sizeof(zero));
        if (result != CUDA_SUCCESS) {
            if (allocate_sweeps)
                (void)cuMemFree_v2(sweeps);
            (void)cuMemFree_v2(residual);
            return from_driver(result);
        }
    }
    if (allocate_sweeps) {
        const int32_t zero = 0;
        CUresult result = cuMemcpyHtoD_v2(sweeps, &zero, sizeof(zero));
        if (result != CUDA_SUCCESS) {
            if (allocate_residual)
                (void)cuMemFree_v2(residual);
            (void)cuMemFree_v2(sweeps);
            return from_driver(result);
        }
    }
    info->device_context = current;
    info->device_context_id = context_id;
    info->device_residual = residual;
    info->device_sweeps = sweeps;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnCreateSyevjInfo(syevjInfo_t *out)
{
    CUSOLVER_API_GUARD;
    if (!out)
        return CUSOLVER_STATUS_INVALID_VALUE;
    *out = NULL;
    syevjInfo_t info = calloc(1, sizeof(*info));
    if (!info)
        return CUSOLVER_STATUS_ALLOC_FAILED;
    info->max_sweeps = 100;
    info->sort_eig = 1;
    pthread_mutex_lock(&syevj_infos_lock);
    info->next = syevj_infos;
    syevj_infos = info;
    pthread_mutex_unlock(&syevj_infos_lock);
    *out = info;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnDestroySyevjInfo(syevjInfo_t info)
{
    CUSOLVER_API_GUARD;
    pthread_mutex_lock(&syevj_infos_lock);
    syevjInfo_t *link = syevj_info_link(info);
    syevjInfo_t found = *link;
    if (!found) {
        pthread_mutex_unlock(&syevj_infos_lock);
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    if (found->device_context) {
        CUcontext current;
        unsigned long long context_id;
        if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
            current != found->device_context ||
            cuCtxGetId(current, &context_id) != CUDA_SUCCESS ||
            context_id != found->device_context_id) {
            pthread_mutex_unlock(&syevj_infos_lock);
            return CUSOLVER_STATUS_INVALID_VALUE;
        }
        if (found->device_residual) {
            CUresult result = cuMemFree_v2(found->device_residual);
            if (result != CUDA_SUCCESS) {
                pthread_mutex_unlock(&syevj_infos_lock);
                return from_driver(result);
            }
            found->device_residual = 0;
        }
        if (found->device_sweeps) {
            CUresult result = cuMemFree_v2(found->device_sweeps);
            if (result != CUDA_SUCCESS) {
                pthread_mutex_unlock(&syevj_infos_lock);
                return from_driver(result);
            }
            found->device_sweeps = 0;
        }
    }
    *link = found->next;
    pthread_mutex_unlock(&syevj_infos_lock);
    free(found);
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXsyevjSetTolerance(syevjInfo_t info,
                                                           double tolerance)
{
    CUSOLVER_API_GUARD;
    if (!isfinite(tolerance) || tolerance < 0.0)
        return CUSOLVER_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&syevj_infos_lock);
    if (!*syevj_info_link(info)) {
        pthread_mutex_unlock(&syevj_infos_lock);
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    info->tolerance = tolerance;
    info->tolerance_set = 1;
    pthread_mutex_unlock(&syevj_infos_lock);
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXsyevjSetMaxSweeps(syevjInfo_t info,
                                                           int max_sweeps)
{
    CUSOLVER_API_GUARD;
    if (max_sweeps < 0)
        return CUSOLVER_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&syevj_infos_lock);
    if (!*syevj_info_link(info)) {
        pthread_mutex_unlock(&syevj_infos_lock);
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    info->max_sweeps = max_sweeps;
    pthread_mutex_unlock(&syevj_infos_lock);
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXsyevjSetSortEig(syevjInfo_t info,
                                                        int sort_eig)
{
    CUSOLVER_API_GUARD;
    if (sort_eig != 0 && sort_eig != 1)
        return CUSOLVER_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&syevj_infos_lock);
    if (!*syevj_info_link(info)) {
        pthread_mutex_unlock(&syevj_infos_lock);
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    info->sort_eig = sort_eig;
    pthread_mutex_unlock(&syevj_infos_lock);
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t syevj_get_output(cusolverDnHandle_t handle,
                                         syevjInfo_t info, void *out,
                                         bool residual)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (!out)
        return CUSOLVER_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&syevj_infos_lock);
    if (!*syevj_info_link(info)) {
        pthread_mutex_unlock(&syevj_infos_lock);
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    if (info->last_was_batched) {
        pthread_mutex_unlock(&syevj_infos_lock);
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
    if (!info->device_context) {
        if (residual)
            *(double *)out = 0.0;
        else
            *(int *)out = 0;
        pthread_mutex_unlock(&syevj_infos_lock);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (handle->context != info->device_context ||
        handle->context_id != info->device_context_id) {
        pthread_mutex_unlock(&syevj_infos_lock);
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    CUresult result = cuStreamSynchronize(handle->stream);
    if (result == CUDA_SUCCESS) {
        result = residual ?
            cuMemcpyDtoH(out, info->device_residual, sizeof(double)) :
            cuMemcpyDtoH(out, info->device_sweeps, sizeof(int32_t));
    }
    pthread_mutex_unlock(&syevj_infos_lock);
    return from_driver(result);
}

cusolverStatus_t CUSOLVERAPI cusolverDnXsyevjGetResidual(
    cusolverDnHandle_t handle, syevjInfo_t info, double *residual)
{
    CUSOLVER_API_GUARD;
    return syevj_get_output(handle, info, residual, true);
}

cusolverStatus_t CUSOLVERAPI cusolverDnXsyevjGetSweeps(
    cusolverDnHandle_t handle, syevjInfo_t info, int *executed_sweeps)
{
    CUSOLVER_API_GUARD;
    return syevj_get_output(handle, info, executed_sweeps, false);
}

struct syevj_config {
    double tolerance;
    int tolerance_set;
    int max_sweeps;
    int sort_eig;
    CUdeviceptr residual;
    CUdeviceptr sweeps;
};

static cusolverStatus_t syevj_snapshot(cusolverDnHandle_t handle,
                                       syevjInfo_t info, bool need_outputs,
                                       struct syevj_config *config)
{
    pthread_mutex_lock(&syevj_infos_lock);
    if (!*syevj_info_link(info)) {
        pthread_mutex_unlock(&syevj_infos_lock);
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    cusolverStatus_t status = CUSOLVER_STATUS_SUCCESS;
    if (need_outputs)
        status = ensure_syevj_outputs(handle, info);
    if (status == CUSOLVER_STATUS_SUCCESS) {
        config->tolerance = info->tolerance;
        config->tolerance_set = info->tolerance_set;
        config->max_sweeps = info->max_sweeps;
        config->sort_eig = info->sort_eig;
        config->residual = need_outputs ? info->device_residual : 0;
        config->sweeps = need_outputs ? info->device_sweeps : 0;
    }
    pthread_mutex_unlock(&syevj_infos_lock);
    return status;
}

static bool jacobi_workspace_elements(int64_t n, int64_t batch_size,
                                      cusolverEigMode_t jobz,
                                      size_t *elements)
{
    if (n < 0 || batch_size < 1 || batch_size > UINT32_MAX ||
        (jobz != CUSOLVER_EIG_MODE_NOVECTOR &&
         jobz != CUSOLVER_EIG_MODE_VECTOR))
        return false;
    if (jobz == CUSOLVER_EIG_MODE_NOVECTOR || n == 0) {
        *elements = 1;
        return true;
    }
    if ((uint64_t)n > SIZE_MAX / (size_t)n)
        return false;
    const size_t matrix_elements = (size_t)n * (size_t)n;
    if ((uint64_t)batch_size > SIZE_MAX / matrix_elements)
        return false;
    *elements = matrix_elements * (size_t)batch_size;
    return *elements <= INT_MAX;
}

static cusolverStatus_t syevj_buffer_size(cusolverDnHandle_t handle,
                                           cusolverEigMode_t jobz,
                                           cublasFillMode_t uplo, int64_t n,
                                           int64_t lda, int64_t batch_size,
                                           syevjInfo_t info, int *lwork)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (!lwork || !valid_syevj_info(info) ||
        (jobz != CUSOLVER_EIG_MODE_NOVECTOR &&
         jobz != CUSOLVER_EIG_MODE_VECTOR) || !valid_uplo(uplo) ||
        n < 0 || n > 32768 || lda < (n ? n : 1) || batch_size < 1 ||
        batch_size > INT_MAX)
        return CUSOLVER_STATUS_INVALID_VALUE;
    size_t elements;
    if ((uint64_t)lda > UINT32_MAX ||
        !jacobi_workspace_elements(n, batch_size, jobz, &elements))
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    *lwork = (int)elements;
    return CUSOLVER_STATUS_SUCCESS;
}

static bool jacobi_batch_bytes(int64_t n, int64_t lda, int64_t batch_size,
                               size_t width, size_t *bytes)
{
    if (n == 0) {
        *bytes = 0;
        return true;
    }
    const uint64_t items = (uint64_t)n * (uint64_t)lda;
    if (batch_size < 1 || items > SIZE_MAX / (size_t)batch_size)
        return false;
    const size_t count = (size_t)items * (size_t)batch_size;
    if (count > SIZE_MAX / width)
        return false;
    *bytes = count * width;
    return true;
}

static cusolverStatus_t syevj_solve(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo,
    int64_t n, void *a, int64_t lda, void *w, void *work, int64_t lwork,
    size_t a_width, size_t w_width, enum solver_kernel kernel,
    int *dev_info, syevjInfo_t info, int64_t batch_size,
    int generic_call, int batched_api,
    const struct syevj_config *generic_config)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (info && !valid_syevj_info(info))
        return invalid_argument(handle, dev_info, generic_call ? 1 : 10,
                                a, w, work);
    if (!generic_config && !info)
        return invalid_argument(handle, dev_info, generic_call ? 1 : 10,
                                a, w, work);
    const struct eigen_argument_positions *args = generic_call ?
        &generic_eigen_arguments : &legacy_eigen_arguments;
    const int batch_arg = generic_call ? 16 : 11;
    if (jobz != CUSOLVER_EIG_MODE_NOVECTOR &&
        jobz != CUSOLVER_EIG_MODE_VECTOR)
        return invalid_argument(handle, dev_info, args->jobz, a, w, work);
    if (!valid_uplo(uplo))
        return invalid_argument(handle, dev_info, args->uplo, a, w, work);
    if (n < 0 || n > 32768)
        return invalid_argument(handle, dev_info, args->n, a, w, work);
    if (lda < (n ? n : 1) || (uint64_t)lda > UINT32_MAX)
        return invalid_argument(handle, dev_info, args->lda, a, w, work);
    if (batch_size < 1 || batch_size > INT_MAX)
        return invalid_argument(handle, dev_info, batch_arg, a, w, work);

    size_t required_elements;
    size_t required_a_bytes;
    if (!a_width || !w_width ||
        !jacobi_workspace_elements(n, batch_size, jobz,
                                   &required_elements) ||
        required_elements > SIZE_MAX / a_width ||
        !jacobi_batch_bytes(n, lda, batch_size, a_width,
                            &required_a_bytes))
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    const size_t workspace_bytes = required_elements * a_width;
    if (lwork < 0 || (uint64_t)lwork * a_width < workspace_bytes)
        return invalid_argument(handle, dev_info, args->workspace_size, a, w, work);

    size_t eigenvalue_bytes = 0;
    if ((size_t)n > SIZE_MAX / w_width ||
        (size_t)n * w_width > SIZE_MAX / (size_t)batch_size)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    eigenvalue_bytes = (size_t)n * w_width * (size_t)batch_size;
    const size_t actual_work_bytes = (size_t)lwork * a_width;
    const size_t info_bytes = (size_t)batch_size * sizeof(int);
    if (!device_span(dev_info, info_bytes, _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (required_a_bytes && !device_span(a, required_a_bytes, a_width))
        return invalid_argument(handle, dev_info, args->matrix, a, w, work);
    if (!device_span(w, eigenvalue_bytes, w_width))
        return invalid_argument(handle, dev_info, args->eigenvalues, a, w, work);
    if (!device_span(work, actual_work_bytes, a_width))
        return invalid_argument(handle, dev_info, args->workspace, a, w, work);
    if (overlaps(a, required_a_bytes, w, eigenvalue_bytes) ||
        overlaps(a, required_a_bytes, work, actual_work_bytes) ||
        overlaps(w, eigenvalue_bytes, work, actual_work_bytes) ||
        overlaps(dev_info, info_bytes, a, required_a_bytes) ||
        overlaps(dev_info, info_bytes, w, eigenvalue_bytes) ||
        overlaps(dev_info, info_bytes, work, actual_work_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;

    struct syevj_config config;
    if (generic_config) {
        config = *generic_config;
    } else {
        status = syevj_snapshot(handle, info, !batched_api, &config);
        if (status != CUSOLVER_STATUS_SUCCESS)
            return status;
        pthread_mutex_lock(&syevj_infos_lock);
        info->last_was_batched = batched_api;
        pthread_mutex_unlock(&syevj_infos_lock);
    }
    if (!config.tolerance_set)
        config.tolerance = w_width == sizeof(float) ?
            1.1920928955078125e-7 : 2.2204460492503131e-16;

    nvk_cusolver_eigen_params params = {
        .a = (uintptr_t)a,
        .w = (uintptr_t)w,
        .work = (uintptr_t)work,
        .info = (uintptr_t)dev_info,
        .n = (uint32_t)n,
        .lda = (uint32_t)lda,
        .uplo = uplo == CUBLAS_FILL_MODE_UPPER,
        .jobz = jobz == CUSOLVER_EIG_MODE_VECTOR,
        .residual = config.residual,
        .sweeps = config.sweeps,
        .tolerance = config.tolerance,
        .max_sweeps = (uint32_t)config.max_sweeps,
        .batch_size = (uint32_t)batch_size,
        .flags = NVK_CUSOLVER_EIGEN_FLAG_SYEVJ |
            (batched_api ? NVK_CUSOLVER_EIGEN_FLAG_BATCHED : 0),
        .sort_eig = (uint32_t)config.sort_eig
    };
    return launch(handle, EIGEN_IMAGE, kernel, (unsigned int)batch_size,
                  &params);
}

#define DEFINE_SYEVJ(prefix, scalar, real_scalar, width, real_width, kernel) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##_bufferSize( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, \
    int n, const scalar *a, int lda, const real_scalar *w, int *lwork, \
    syevjInfo_t params) \
{ \
    CUSOLVER_API_GUARD; \
    (void)a; (void)w; \
    return syevj_buffer_size(handle, jobz, uplo, n, lda, 1, params, lwork); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, \
    int n, scalar *a, int lda, real_scalar *w, scalar *work, int lwork, \
    int *info, syevjInfo_t params) \
{ \
    CUSOLVER_API_GUARD; \
    return syevj_solve(handle, jobz, uplo, n, a, lda, w, work, lwork, \
                       width, real_width, kernel, info, params, 1, 0, 0, NULL); \
}

DEFINE_SYEVJ(Ssyevj, float, float, sizeof(float), sizeof(float), EIGEN_JACOBI_S32)
DEFINE_SYEVJ(Dsyevj, double, double, sizeof(double), sizeof(double), EIGEN_JACOBI_S64)
DEFINE_SYEVJ(Cheevj, cuComplex, float, sizeof(cuComplex), sizeof(float), EIGEN_JACOBI_C32)
DEFINE_SYEVJ(Zheevj, cuDoubleComplex, double, sizeof(cuDoubleComplex), \
             sizeof(double), EIGEN_JACOBI_C64)
#undef DEFINE_SYEVJ

#define DEFINE_SYEVJ_BATCHED(prefix, scalar, real_scalar, width, real_width, kernel) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##_bufferSize( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, \
    int n, const scalar *a, int lda, const real_scalar *w, int *lwork, \
    syevjInfo_t params, int batchSize) \
{ \
    CUSOLVER_API_GUARD; \
    (void)a; (void)w; \
    return syevj_buffer_size(handle, jobz, uplo, n, lda, batchSize, params, lwork); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, cublasFillMode_t uplo, \
    int n, scalar *a, int lda, real_scalar *w, scalar *work, int lwork, \
    int *info, syevjInfo_t params, int batchSize) \
{ \
    CUSOLVER_API_GUARD; \
    return syevj_solve(handle, jobz, uplo, n, a, lda, w, work, lwork, \
                       width, real_width, kernel, info, params, batchSize, \
                       0, 1, NULL); \
}

DEFINE_SYEVJ_BATCHED(SsyevjBatched, float, float, sizeof(float), sizeof(float), EIGEN_JACOBI_S32)
DEFINE_SYEVJ_BATCHED(DsyevjBatched, double, double, sizeof(double), sizeof(double), EIGEN_JACOBI_S64)
DEFINE_SYEVJ_BATCHED(CheevjBatched, cuComplex, float, sizeof(cuComplex), sizeof(float), EIGEN_JACOBI_C32)
DEFINE_SYEVJ_BATCHED(ZheevjBatched, cuDoubleComplex, double, sizeof(cuDoubleComplex), \
                     sizeof(double), EIGEN_JACOBI_C64)
#undef DEFINE_SYEVJ_BATCHED

#include "cusolver_gesvdj_impl.inc"

static enum solver_kernel jacobi_kernel_for(enum solver_kernel kernel)
{
    switch (kernel) {
    case EIGEN_S32: return EIGEN_JACOBI_S32;
    case EIGEN_S64: return EIGEN_JACOBI_S64;
    case EIGEN_C32: return EIGEN_JACOBI_C32;
    case EIGEN_C64: return EIGEN_JACOBI_C64;
    default: return SOLVER_KERNEL_COUNT;
    }
}

static bool generic_batched_shape(cusolverEigMode_t jobz,
                                  cublasFillMode_t uplo, int64_t n,
                                  int64_t lda, int64_t batch_size,
                                  size_t a_width, size_t *workspace_elements)
{
    if ((jobz != CUSOLVER_EIG_MODE_NOVECTOR &&
         jobz != CUSOLVER_EIG_MODE_VECTOR) || !valid_uplo(uplo) || n < 0 ||
        n > 32768 || lda < (n ? n : 1) || batch_size < 1 ||
        batch_size > INT_MAX || (uint64_t)lda > UINT32_MAX)
        return false;
    uint64_t elements = (uint64_t)n * (uint64_t)lda;
    if (batch_size && elements > (uint64_t)INT32_MAX / (uint64_t)batch_size)
        return false;
    return jacobi_workspace_elements(n, batch_size, jobz, workspace_elements) &&
           *workspace_elements <= SIZE_MAX / a_width;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXsyevBatched_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params,
    cusolverEigMode_t jobz, cublasFillMode_t uplo, int64_t n,
    cudaDataType data_type_a, const void *a, int64_t lda,
    cudaDataType data_type_w, const void *w, cudaDataType compute_type,
    size_t *device_workspace_bytes, size_t *host_workspace_bytes,
    int64_t batch_size)
{
    CUSOLVER_API_GUARD;
    (void)a;
    (void)w;
    if (!device_workspace_bytes || !host_workspace_bytes || !valid_params(params))
        return CUSOLVER_STATUS_INVALID_VALUE;
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    const struct eigen_type_variant *variant = generic_eigen_variant(
        data_type_a, data_type_w, compute_type);
    if (!variant)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    size_t elements;
    if (!generic_batched_shape(jobz, uplo, n, lda, batch_size,
                               variant->matrix_width, &elements))
        return CUSOLVER_STATUS_INVALID_VALUE;
    *device_workspace_bytes = elements * variant->matrix_width;
    *host_workspace_bytes = 0;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXsyevBatched(
    cusolverDnHandle_t handle, cusolverDnParams_t params,
    cusolverEigMode_t jobz, cublasFillMode_t uplo, int64_t n,
    cudaDataType data_type_a, void *a, int64_t lda,
    cudaDataType data_type_w, void *w, cudaDataType compute_type,
    void *device_workspace, size_t device_workspace_bytes,
    void *host_workspace, size_t host_workspace_bytes, int *info,
    int64_t batch_size)
{
    CUSOLVER_API_GUARD;
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (!valid_params(params))
        return invalid_argument(handle, info, 1, a, w, device_workspace);
    (void)host_workspace;
    if (host_workspace_bytes)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    const struct eigen_type_variant *variant = generic_eigen_variant(
        data_type_a, data_type_w, compute_type);
    if (!variant)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    const enum solver_kernel kernel = jacobi_kernel_for(variant->kernel);
    const struct syevj_config config = {
        .tolerance = 0.0,
        .tolerance_set = 0,
        .max_sweeps = 100,
        .sort_eig = 1,
        .residual = 0,
        .sweeps = 0
    };
    size_t lwork_elements = device_workspace_bytes / variant->matrix_width;
    if (lwork_elements > INT_MAX)
        lwork_elements = INT_MAX;
    return syevj_solve(handle, jobz, uplo, n, a, lda, w, device_workspace,
                       (int64_t)lwork_elements,
                       variant->matrix_width, variant->eigenvalue_width,
                       kernel, info, NULL, batch_size, 1, 1, &config);
}

cusolverStatus_t CUSOLVERAPI cusolverDnXpotrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    cudaDataType type_a, const void *a, int64_t lda, cudaDataType compute_type,
    size_t *device_workspace_bytes, size_t *host_workspace_bytes)
{
    CUSOLVER_API_GUARD;
    (void)a;
    if (!device_workspace_bytes || !host_workspace_bytes || !valid_params(params))
        return CUSOLVER_STATUS_INVALID_VALUE;
    cusolverStatus_t status = factor_buffer_size(handle, uplo, n, lda);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (!cholesky_variant(type_a) || type_a != compute_type)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    *device_workspace_bytes = 0;
    *host_workspace_bytes = 0;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXpotrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    cudaDataType type_a, void *a, int64_t lda, cudaDataType compute_type,
    void *device_workspace, size_t device_workspace_bytes,
    void *host_workspace, size_t host_workspace_bytes, int *info)
{
    CUSOLVER_API_GUARD;
    const bool params_valid = valid_params(params);
    if (!params_valid || (host_workspace_bytes && !host_workspace)) {
        cusolverStatus_t status = validate_handle(handle);
        if (status != CUSOLVER_STATUS_SUCCESS)
            return status;
        int argument = !params_valid ? 1 : factor_shape_error(uplo, n, lda, true);
        return invalid_argument(handle, info, argument ? argument : 10,
                                a, NULL, device_workspace);
    }
    return factor(handle, uplo, n, a, lda, type_a, compute_type, device_workspace,
                  device_workspace_bytes, true, info);
}

cusolverStatus_t CUSOLVERAPI cusolverDnXpotrs(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    int64_t nrhs, cudaDataType type_a, const void *a, int64_t lda, cudaDataType type_b,
    void *b, int64_t ldb, int *info)
{
    CUSOLVER_API_GUARD;
    if (!valid_params(params)) {
        cusolverStatus_t status = validate_handle(handle);
        if (status != CUSOLVER_STATUS_SUCCESS)
            return status;
        return invalid_argument(handle, info, 1, a, b, NULL);
    }
    return solve(handle, uplo, n, nrhs, a, lda, b, ldb, type_a, type_b, true, info);
}

cusolverStatus_t CUSOLVERAPI cusolverDnPotrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    cudaDataType type_a, const void *a, int64_t lda, cudaDataType compute_type,
    size_t *workspace_bytes)
{
    CUSOLVER_API_GUARD;
    size_t host_bytes;
    return cusolverDnXpotrf_bufferSize(handle, params, uplo, n, type_a, a, lda,
                                      compute_type, workspace_bytes, &host_bytes);
}

cusolverStatus_t CUSOLVERAPI cusolverDnPotrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    cudaDataType type_a, void *a, int64_t lda, cudaDataType compute_type,
    void *workspace, size_t workspace_bytes, int *info)
{
    CUSOLVER_API_GUARD;
    return cusolverDnXpotrf(handle, params, uplo, n, type_a, a, lda, compute_type,
                           workspace, workspace_bytes, NULL, 0, info);
}

cusolverStatus_t CUSOLVERAPI cusolverDnPotrs(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasFillMode_t uplo, int64_t n,
    int64_t nrhs, cudaDataType type_a, const void *a, int64_t lda, cudaDataType type_b,
    void *b, int64_t ldb, int *info)
{
    CUSOLVER_API_GUARD;
    return cusolverDnXpotrs(handle, params, uplo, n, nrhs, type_a, a, lda, type_b, b, ldb, info);
}

static cusolverStatus_t lu_write_info(cusolverDnHandle_t handle, int *info, int code)
{
    nvk_cusolver_getrf_params params = {
        .info = (uintptr_t)info, .n = (uint32_t)code
    };
    return launch(handle, LU_IMAGE, FACTOR_F32, 1, &params);
}

static cusolverStatus_t lu_invalid_argument(cusolverDnHandle_t handle, int *info, int position,
                                           const void *first, const void *second,
                                           const void *third)
{
    if (separate_info(info, first, second, third))
        (void)lu_write_info(handle, info, -position);
    return CUSOLVER_STATUS_INVALID_VALUE;
}

static int getrf_shape_error(int64_t m, int64_t n, int64_t lda, bool generic)
{
    if (m < 0)
        return generic ? 2 : 1;
    if (n < 0)
        return generic ? 3 : 2;
    if (lda < (m ? m : 1))
        return generic ? 6 : 4;
    return 0;
}

static cusolverStatus_t getrf_buffer_size(cusolverDnHandle_t handle, int64_t m, int64_t n,
                                         int64_t lda)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (getrf_shape_error(m, n, lda, false))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (m > INT_MAX || n > INT_MAX || lda > UINT32_MAX)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t getrf(cusolverDnHandle_t handle, cusolverDnParams_t params,
                             int64_t m, int64_t n, void *a, int64_t lda, void *pivots,
                             cudaDataType type, cudaDataType compute_type, bool generic,
                             void *workspace, size_t workspace_bytes,
                             void *host_workspace, size_t host_workspace_bytes, int *info)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    int argument = generic && !valid_params(params) ? 1 : getrf_shape_error(m, n, lda, generic);
    if (!argument && host_workspace_bytes && !host_workspace)
        argument = 11;
    if (argument)
        return lu_invalid_argument(handle, info, argument, a, pivots, workspace);
    const size_t width = generic ? scalar_width(type) : legacy_lu_scalar_width(type);
    if (!width || type != compute_type || m > INT_MAX || n > INT_MAX || lda > UINT32_MAX)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (!m || !n)
        return lu_write_info(handle, info, 0);

    size_t a_bytes;
    size_t pivot_width = generic ? sizeof(int64_t) : sizeof(int);
    size_t pivot_bytes = pivots ? (size_t)(m < n ? m : n) * pivot_width : 0;
    if (!matrix_span(a, m, n, lda, width, &a_bytes))
        return lu_invalid_argument(handle, info, generic ? 5 : 3, a, pivots, workspace);
    if (!device_span(pivots, pivot_bytes, pivot_width))
        return lu_invalid_argument(handle, info, generic ? 7 : 6, a, pivots, workspace);
    if (!device_span(workspace, workspace_bytes, 1))
        return lu_invalid_argument(handle, info, 9, a, pivots, workspace);
    if (overlaps(a, a_bytes, pivots, pivot_bytes) ||
        overlaps(info, sizeof(*info), a, a_bytes) ||
        overlaps(info, sizeof(*info), pivots, pivot_bytes) ||
        overlaps(info, sizeof(*info), workspace, workspace_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;

    nvk_cusolver_getrf_params launch_params = {
        .a = (uintptr_t)a, .pivots = (uintptr_t)pivots, .info = (uintptr_t)info,
        .m = (uint32_t)m, .n = (uint32_t)n, .lda = (uint32_t)lda, .pivot64 = generic
    };
    enum solver_kernel kernel;
    switch (type) {
    case CUDA_R_32F: kernel = FACTOR_F32; break;
    case CUDA_R_64F: kernel = FACTOR_F64; break;
    case CUDA_C_32F: kernel = FACTOR_C32; break;
    case CUDA_C_64F: kernel = FACTOR_C64; break;
    default: return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
    return launch(handle, LU_IMAGE, kernel, 1, &launch_params);
}

static int getrs_shape_error(cublasOperation_t trans, int64_t n, int64_t nrhs,
                            int64_t lda, int64_t ldb, bool generic)
{
    if (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C)
        return generic ? 2 : 1;
    if (n < 0)
        return generic ? 3 : 2;
    if (nrhs < 0)
        return generic ? 4 : 3;
    if (lda < (n ? n : 1))
        return generic ? 7 : 5;
    if (ldb < (n ? n : 1))
        return generic ? 11 : 8;
    return 0;
}

static cusolverStatus_t getrs(cusolverDnHandle_t handle, cusolverDnParams_t params,
                             cublasOperation_t trans, int64_t n, int64_t nrhs,
                             const void *a, int64_t lda, const void *pivots, void *b, int64_t ldb,
                             cudaDataType type, cudaDataType type_b, bool generic, int *info)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    int argument = generic && !valid_params(params)
        ? 1 : getrs_shape_error(trans, n, nrhs, lda, ldb, generic);
    if (argument)
        return lu_invalid_argument(handle, info, argument, a, b, pivots);
    const size_t width = generic ? scalar_width(type) : legacy_lu_scalar_width(type);
    if (!width || type != type_b || n > INT_MAX || nrhs > UINT32_MAX ||
        lda > UINT32_MAX || ldb > UINT32_MAX)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (!n || !nrhs)
        return lu_write_info(handle, info, 0);

    size_t a_bytes, b_bytes;
    size_t pivot_width = generic ? sizeof(int64_t) : sizeof(int);
    size_t pivot_bytes = pivots ? (size_t)n * pivot_width : 0;
    if (!matrix_span(a, n, n, lda, width, &a_bytes))
        return lu_invalid_argument(handle, info, generic ? 6 : 4, a, b, pivots);
    if (!device_span(pivots, pivot_bytes, pivot_width))
        return lu_invalid_argument(handle, info, generic ? 8 : 6, a, b, pivots);
    if (!matrix_span(b, n, nrhs, ldb, width, &b_bytes))
        return lu_invalid_argument(handle, info, generic ? 10 : 7, a, b, pivots);
    if (overlaps(a, a_bytes, b, b_bytes) || overlaps(pivots, pivot_bytes, b, b_bytes) ||
        overlaps(info, sizeof(*info), a, a_bytes) || overlaps(info, sizeof(*info), b, b_bytes) ||
        overlaps(info, sizeof(*info), pivots, pivot_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;

    nvk_cusolver_getrs_params launch_params = {
        .a = (uintptr_t)a, .pivots = (uintptr_t)pivots, .b = (uintptr_t)b, .info = (uintptr_t)info,
        .n = (uint32_t)n, .nrhs = (uint32_t)nrhs, .lda = (uint32_t)lda, .ldb = (uint32_t)ldb,
        .transpose = (uint32_t)trans, .pivot64 = generic
    };
    const unsigned int blocks = ((uint32_t)nrhs - 1) / NVK_CUSOLVER_LU_THREADS + 1;
    enum solver_kernel kernel;
    switch (type) {
    case CUDA_R_32F: kernel = SOLVE_F32; break;
    case CUDA_R_64F: kernel = SOLVE_F64; break;
    case CUDA_C_32F: kernel = SOLVE_C32; break;
    case CUDA_C_64F: kernel = SOLVE_C64; break;
    default: return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
    return launch(handle, LU_IMAGE, kernel, blocks, &launch_params);
}

#define DEFINE_TYPED_LU(prefix, scalar, type) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##getrf_bufferSize( \
    cusolverDnHandle_t handle, int m, int n, scalar *a, int lda, int *lwork) \
{ \
    CUSOLVER_API_GUARD; \
    (void)a; \
    if (!lwork) \
        return CUSOLVER_STATUS_INVALID_VALUE; \
    cusolverStatus_t status = getrf_buffer_size(handle, m, n, lda); \
    if (status == CUSOLVER_STATUS_SUCCESS) \
        *lwork = 0; \
    return status; \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##getrf( \
    cusolverDnHandle_t handle, int m, int n, scalar *a, int lda, scalar *workspace, \
    int *pivots, int *info) \
{ \
    CUSOLVER_API_GUARD; \
    return getrf(handle, NULL, m, n, a, lda, pivots, type, type, false, \
                 workspace, 0, NULL, 0, info); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##getrs( \
    cusolverDnHandle_t handle, cublasOperation_t trans, int n, int nrhs, \
    const scalar *a, int lda, const int *pivots, scalar *b, int ldb, int *info) \
{ \
    CUSOLVER_API_GUARD; \
    return getrs(handle, NULL, trans, n, nrhs, a, lda, pivots, b, ldb, type, type, false, info); \
}

DEFINE_TYPED_LU(S, float, CUDA_R_32F)
DEFINE_TYPED_LU(D, double, CUDA_R_64F)
DEFINE_TYPED_LU(C, cuComplex, CUDA_C_32F)
DEFINE_TYPED_LU(Z, cuDoubleComplex, CUDA_C_64F)
#undef DEFINE_TYPED_LU

cusolverStatus_t CUSOLVERAPI cusolverDnXgetrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType type_a, const void *a, int64_t lda, cudaDataType compute_type,
    size_t *device_workspace_bytes, size_t *host_workspace_bytes)
{
    CUSOLVER_API_GUARD;
    (void)a;
    if (!device_workspace_bytes || !host_workspace_bytes || !valid_params(params))
        return CUSOLVER_STATUS_INVALID_VALUE;
    cusolverStatus_t status = getrf_buffer_size(handle, m, n, lda);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (!scalar_width(type_a) || type_a != compute_type)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    *device_workspace_bytes = 0;
    *host_workspace_bytes = 0;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXgetrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType type_a, void *a, int64_t lda, int64_t *pivots, cudaDataType compute_type,
    void *device_workspace, size_t device_workspace_bytes,
    void *host_workspace, size_t host_workspace_bytes, int *info)
{
    CUSOLVER_API_GUARD;
    return getrf(handle, params, m, n, a, lda, pivots, type_a, compute_type, true,
                 device_workspace, device_workspace_bytes, host_workspace, host_workspace_bytes, info);
}

cusolverStatus_t CUSOLVERAPI cusolverDnXgetrs(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasOperation_t trans,
    int64_t n, int64_t nrhs, cudaDataType type_a, const void *a, int64_t lda,
    const int64_t *pivots, cudaDataType type_b, void *b, int64_t ldb, int *info)
{
    CUSOLVER_API_GUARD;
    return getrs(handle, params, trans, n, nrhs, a, lda, pivots, b, ldb, type_a, type_b, true,
                 info);
}

cusolverStatus_t CUSOLVERAPI cusolverDnGetrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType type_a, const void *a, int64_t lda, cudaDataType compute_type,
    size_t *workspace_bytes)
{
    CUSOLVER_API_GUARD;
    size_t host_bytes;
    return cusolverDnXgetrf_bufferSize(handle, params, m, n, type_a, a, lda, compute_type,
                                      workspace_bytes, &host_bytes);
}

cusolverStatus_t CUSOLVERAPI cusolverDnGetrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m, int64_t n,
    cudaDataType type_a, void *a, int64_t lda, int64_t *pivots, cudaDataType compute_type,
    void *workspace, size_t workspace_bytes, int *info)
{
    CUSOLVER_API_GUARD;
    return cusolverDnXgetrf(handle, params, m, n, type_a, a, lda, pivots, compute_type,
                           workspace, workspace_bytes, NULL, 0, info);
}

cusolverStatus_t CUSOLVERAPI cusolverDnGetrs(
    cusolverDnHandle_t handle, cusolverDnParams_t params, cublasOperation_t trans,
    int64_t n, int64_t nrhs, cudaDataType type_a, const void *a, int64_t lda,
    const int64_t *pivots, cudaDataType type_b, void *b, int64_t ldb, int *info)
{
    CUSOLVER_API_GUARD;
    return cusolverDnXgetrs(handle, params, trans, n, nrhs, type_a, a, lda, pivots, type_b,
                           b, ldb, info);
}

static int geqrf_shape_error(int m, int n, int lda)
{
    if (m < 0)
        return 2;
    if (n < 0)
        return 3;
    if (lda < (m ? m : 1))
        return 5;
    return 0;
}

static cusolverStatus_t geqrf_buffer_size(cusolverDnHandle_t handle,
                                          int m, int n, int lda)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (geqrf_shape_error(m, n, lda))
        return CUSOLVER_STATUS_INVALID_VALUE;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t geqrf(cusolverDnHandle_t handle, int m, int n,
                              void *a, int lda, void *tau, cudaDataType type,
                              void *workspace, int lwork, int *info)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    const int argument = geqrf_shape_error(m, n, lda);
    if (argument)
        return invalid_argument(handle, info, argument, a, tau, workspace);
    if (lwork < 0)
        return invalid_argument(handle, info, 8, a, tau, workspace);

    const size_t width = scalar_width(type);
    if (!width)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;

    const int steps = m < n ? m : n;
    size_t matrix_bytes = 0;
    size_t tau_bytes = 0;
    const size_t workspace_bytes = (size_t)lwork * width;
    if (m && n && !matrix_span(a, m, n, lda, width, &matrix_bytes))
        return invalid_argument(handle, info, 4, a, tau, workspace);
    if (steps) {
        tau_bytes = (size_t)steps * width;
        if (!device_span(tau, tau_bytes, width))
            return invalid_argument(handle, info, 6, a, tau, workspace);
    }
    if (!device_span(workspace, workspace_bytes, width))
        return invalid_argument(handle, info, 7, a, tau, workspace);
    if (overlaps(a, matrix_bytes, tau, tau_bytes) ||
        overlaps(info, sizeof(*info), a, matrix_bytes) ||
        overlaps(info, sizeof(*info), tau, tau_bytes) ||
        overlaps(info, sizeof(*info), workspace, workspace_bytes) ||
        overlaps(workspace, workspace_bytes, a, matrix_bytes) ||
        overlaps(workspace, workspace_bytes, tau, tau_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;

    nvk_cusolver_geqrf_params launch_params = {
        .a = (uintptr_t)a, .tau = (uintptr_t)tau, .info = (uintptr_t)info,
        .m = (uint32_t)m, .n = (uint32_t)n, .lda = (uint32_t)lda
    };
    return launch(handle, QR_IMAGE, type == CUDA_R_32F ? QR_F32 : QR_F64,
                  1, &launch_params);
}

#define DEFINE_REAL_GEQRF(prefix, scalar, type) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##geqrf_bufferSize( \
    cusolverDnHandle_t handle, int m, int n, scalar *a, int lda, int *lwork) \
{ \
    CUSOLVER_API_GUARD; \
    (void)a; \
    if (!lwork) \
        return CUSOLVER_STATUS_INVALID_VALUE; \
    cusolverStatus_t status = geqrf_buffer_size(handle, m, n, lda); \
    if (status == CUSOLVER_STATUS_SUCCESS) \
        *lwork = 0; \
    return status; \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##geqrf( \
    cusolverDnHandle_t handle, int m, int n, scalar *a, int lda, scalar *tau, \
    scalar *workspace, int lwork, int *info) \
{ \
    CUSOLVER_API_GUARD; \
    return geqrf(handle, m, n, a, lda, tau, type, workspace, lwork, info); \
}

DEFINE_REAL_GEQRF(S, float, CUDA_R_32F)
DEFINE_REAL_GEQRF(D, double, CUDA_R_64F)
#undef DEFINE_REAL_GEQRF

static bool gesvd_valid_job(signed char job)
{
    return job == 'A' || job == 'S' || job == 'O' || job == 'N';
}

static int gesvd_shape_error(signed char jobu, signed char jobvt,
                             int m, int n, int lda, int ldu, int ldvt)
{
    if (!gesvd_valid_job(jobu))
        return 1;
    if (!gesvd_valid_job(jobvt) || (jobu == 'O' && jobvt == 'O'))
        return 2;
    if (m < 0)
        return 3;
    if (n < 0 || n > m)
        return 4;
    if (lda < (m ? m : 1))
        return 6;
    if (ldu < (m ? m : 1))
        return 10;
    if (ldvt < (n ? n : 1))
        return 12;
    return 0;
}

static size_t gesvd_workspace_elements(int m, int n)
{
    return (size_t)m * (size_t)n + (size_t)n * (size_t)n;
}

static bool separate_info_many(int *info, const void *const *pointers,
                               size_t pointer_count)
{
    CUdeviceptr base;
    size_t size;
    if (!device_span(info, sizeof(*info), _Alignof(int)) ||
        cuMemGetAddressRange_v2(&base, &size, (CUdeviceptr)(uintptr_t)info) != CUDA_SUCCESS)
        return false;
    const uintptr_t begin = (uintptr_t)base;
    for (size_t i = 0; i < pointer_count; ++i) {
        const uintptr_t address = (uintptr_t)pointers[i];
        if (address && address >= begin && address - begin < size)
            return false;
    }
    return true;
}

static cusolverStatus_t gesvd_invalid_argument(cusolverDnHandle_t handle, int *info,
                                               int position,
                                               const void *const *pointers,
                                               size_t pointer_count)
{
    if (separate_info_many(info, pointers, pointer_count))
        (void)write_info(handle, info, -position);
    return CUSOLVER_STATUS_INVALID_VALUE;
}

static cusolverStatus_t gesvd_buffer_size(cusolverDnHandle_t handle,
                                          int m, int n, int *lwork)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (m < 0 || n < 0 || n > m)
        return CUSOLVER_STATUS_INVALID_VALUE;
    if ((uint32_t)m > NVK_CUSOLVER_GESVD_MAX_M ||
        (uint32_t)n > NVK_CUSOLVER_GESVD_MAX_N)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    const size_t required = gesvd_workspace_elements(m, n);
    if (required > INT_MAX)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    *lwork = (int)required;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t gesvd(cusolverDnHandle_t handle,
                              signed char jobu, signed char jobvt,
                              int m, int n, void *a, int lda, void *s,
                              void *u, int ldu, void *vt, int ldvt,
                              void *workspace, int lwork, void *rwork,
                              cudaDataType type, int *info)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;

    const void *all_pointers[] = {a, s, u, vt, workspace, rwork};
    const int argument = gesvd_shape_error(jobu, jobvt, m, n, lda, ldu, ldvt);
    if (argument)
        return gesvd_invalid_argument(handle, info, argument,
                                      all_pointers, sizeof(all_pointers) / sizeof(all_pointers[0]));
    if ((uint32_t)m > NVK_CUSOLVER_GESVD_MAX_M ||
        (uint32_t)n > NVK_CUSOLVER_GESVD_MAX_N)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (lwork < 0)
        return gesvd_invalid_argument(handle, info, 13,
                                      all_pointers, sizeof(all_pointers) / sizeof(all_pointers[0]));

    const size_t width = scalar_width(type);
    if (!width)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;

    const size_t required_elements = gesvd_workspace_elements(m, n);
    if ((size_t)lwork < required_elements)
        return gesvd_invalid_argument(handle, info, 13,
                                      all_pointers, sizeof(all_pointers) / sizeof(all_pointers[0]));
    if ((size_t)lwork > SIZE_MAX / width)
        return CUSOLVER_STATUS_NOT_SUPPORTED;

    size_t a_bytes = 0, s_bytes = 0, u_bytes = 0, vt_bytes = 0, rwork_bytes = 0;
    const size_t workspace_bytes = (size_t)lwork * width;
    if (m && n && !matrix_span(a, m, n, lda, width, &a_bytes))
        return gesvd_invalid_argument(handle, info, 5,
                                      all_pointers, sizeof(all_pointers) / sizeof(all_pointers[0]));
    if (n && !device_span(s, (size_t)n * width, width))
        return gesvd_invalid_argument(handle, info, 7,
                                      all_pointers, sizeof(all_pointers) / sizeof(all_pointers[0]));
    s_bytes = (size_t)n * width;
    if (n && (jobu == 'A' || jobu == 'S')) {
        const int u_columns = jobu == 'A' ? m : n;
        if (!matrix_span(u, m, u_columns, ldu, width, &u_bytes))
            return gesvd_invalid_argument(handle, info, 8,
                                          all_pointers, sizeof(all_pointers) / sizeof(all_pointers[0]));
    }
    if (n && (jobvt == 'A' || jobvt == 'S')) {
        if (!matrix_span(vt, n, n, ldvt, width, &vt_bytes))
            return gesvd_invalid_argument(handle, info, 10,
                                          all_pointers, sizeof(all_pointers) / sizeof(all_pointers[0]));
    }
    if (!device_span(workspace, workspace_bytes, width))
        return gesvd_invalid_argument(handle, info, 12,
                                      all_pointers, sizeof(all_pointers) / sizeof(all_pointers[0]));
    if (rwork && n > 1) {
        rwork_bytes = (size_t)(n - 1) * width;
        if (!device_span(rwork, rwork_bytes, width))
            return gesvd_invalid_argument(handle, info, 14,
                                          all_pointers, sizeof(all_pointers) / sizeof(all_pointers[0]));
    }

    const bool alias = overlaps(info, sizeof(*info), a, a_bytes) ||
        overlaps(info, sizeof(*info), s, s_bytes) ||
        overlaps(info, sizeof(*info), u, u_bytes) ||
        overlaps(info, sizeof(*info), vt, vt_bytes) ||
        overlaps(info, sizeof(*info), workspace, workspace_bytes) ||
        overlaps(info, sizeof(*info), rwork, rwork_bytes) ||
        overlaps(a, a_bytes, s, s_bytes) || overlaps(a, a_bytes, u, u_bytes) ||
        overlaps(a, a_bytes, vt, vt_bytes) || overlaps(a, a_bytes, workspace, workspace_bytes) ||
        overlaps(a, a_bytes, rwork, rwork_bytes) || overlaps(s, s_bytes, u, u_bytes) ||
        overlaps(s, s_bytes, vt, vt_bytes) || overlaps(s, s_bytes, workspace, workspace_bytes) ||
        overlaps(s, s_bytes, rwork, rwork_bytes) || overlaps(u, u_bytes, vt, vt_bytes) ||
        overlaps(u, u_bytes, workspace, workspace_bytes) || overlaps(u, u_bytes, rwork, rwork_bytes) ||
        overlaps(vt, vt_bytes, workspace, workspace_bytes) || overlaps(vt, vt_bytes, rwork, rwork_bytes) ||
        overlaps(workspace, workspace_bytes, rwork, rwork_bytes);
    if (alias)
        return gesvd_invalid_argument(handle, info, 5,
                                      all_pointers, sizeof(all_pointers) / sizeof(all_pointers[0]));

    const nvk_cusolver_gesvd_params params = {
        .a = (uintptr_t)a, .s = (uintptr_t)s, .u = (uintptr_t)u,
        .vt = (uintptr_t)vt, .work = (uintptr_t)workspace,
        .rwork = (uintptr_t)rwork, .info = (uintptr_t)info,
        .m = (uint32_t)m, .n = (uint32_t)n, .lda = (uint32_t)lda,
        .ldu = (uint32_t)ldu, .ldvt = (uint32_t)ldvt,
        .jobu = (uint32_t)(unsigned char)jobu,
        .jobvt = (uint32_t)(unsigned char)jobvt, .reserved = 0
    };
    return launch(handle, GESVD_IMAGE,
                  type == CUDA_R_32F ? GESVD_F32 : GESVD_F64, 1, (void *)&params);
}

#define DEFINE_REAL_GESVD(prefix, scalar, type) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##gesvd_bufferSize( \
    cusolverDnHandle_t handle, int m, int n, int *lwork) \
{ \
    CUSOLVER_API_GUARD; \
    if (!lwork) \
        return CUSOLVER_STATUS_INVALID_VALUE; \
    return gesvd_buffer_size(handle, m, n, lwork); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##gesvd( \
    cusolverDnHandle_t handle, signed char jobu, signed char jobvt, \
    int m, int n, scalar *a, int lda, scalar *s, scalar *u, int ldu, \
    scalar *vt, int ldvt, scalar *workspace, int lwork, scalar *rwork, int *info) \
{ \
    CUSOLVER_API_GUARD; \
    return gesvd(handle, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, \
                 workspace, lwork, rwork, type, info); \
}

DEFINE_REAL_GESVD(S, float, CUDA_R_32F)
DEFINE_REAL_GESVD(D, double, CUDA_R_64F)
#undef DEFINE_REAL_GESVD

static bool complex_gesvd_valid_job(signed char job)
{
    return job == 'A' || job == 'S' || job == 'O' || job == 'N';
}

static int complex_gesvd_shape_error(signed char jobu, signed char jobvt,
                                     int m, int n, int lda, int ldu, int ldvt)
{
    if (!complex_gesvd_valid_job(jobu))
        return 1;
    if (!complex_gesvd_valid_job(jobvt) || (jobu == 'O' && jobvt == 'O'))
        return 2;
    if (m < 0)
        return 3;
    if (n < 0 || n > m)
        return 4;
    if (lda < (m ? m : 1))
        return 6;
    if (ldu < (m ? m : 1))
        return 9;
    if (ldvt < (n ? n : 1))
        return 11;
    return 0;
}

static size_t complex_gesvd_workspace_elements(int m, int n)
{
    return (size_t)m * (size_t)n + (size_t)n * (size_t)n;
}

static bool complex_gesvd_info_separate(
    int *info, const void *const *pointers, size_t pointer_count)
{
    CUdeviceptr base = 0;
    size_t size = 0;
    if (!device_span(info, sizeof(*info), _Alignof(int)) ||
        cuMemGetAddressRange_v2(&base, &size, (CUdeviceptr)(uintptr_t)info) !=
            CUDA_SUCCESS)
        return false;
    const uintptr_t begin = (uintptr_t)base;
    if (size > UINTPTR_MAX - begin)
        return false;
    for (size_t index = 0; index < pointer_count; ++index) {
        const uintptr_t address = (uintptr_t)pointers[index];
        if (address && address >= begin && address - begin < size)
            return false;
    }
    return true;
}

static cusolverStatus_t complex_gesvd_invalid_argument(
    cusolverDnHandle_t handle, int *info, int position,
    const void *const *pointers, size_t pointer_count)
{
    if (complex_gesvd_info_separate(info, pointers, pointer_count))
        (void)write_info(handle, info, -position);
    return CUSOLVER_STATUS_INVALID_VALUE;
}

static cusolverStatus_t complex_gesvd_buffer_size(
    cusolverDnHandle_t handle, int m, int n, int *lwork)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (m < 0 || n < 0 || n > m)
        return CUSOLVER_STATUS_INVALID_VALUE;
    if ((uint32_t)m > NVK_CUSOLVER_COMPLEX_GESVD_MAX_M ||
        (uint32_t)n > NVK_CUSOLVER_COMPLEX_GESVD_MAX_N)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    const size_t required = complex_gesvd_workspace_elements(m, n);
    if (required > INT_MAX)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    *lwork = (int)required;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t complex_gesvd(
    cusolverDnHandle_t handle, signed char jobu, signed char jobvt,
    int m, int n, void *a, int lda, void *s, void *u, int ldu,
    void *vt, int ldvt, void *workspace, int lwork, void *rwork,
    size_t complex_width, size_t real_width, enum solver_kernel kernel,
    int *info)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;

    const void *all_pointers[] = {a, s, u, vt, workspace, rwork};
    const size_t pointer_count = sizeof(all_pointers) / sizeof(all_pointers[0]);
    const int argument = complex_gesvd_shape_error(
        jobu, jobvt, m, n, lda, ldu, ldvt);
    if (argument)
        return complex_gesvd_invalid_argument(
            handle, info, argument, all_pointers, pointer_count);
    if ((uint32_t)m > NVK_CUSOLVER_COMPLEX_GESVD_MAX_M ||
        (uint32_t)n > NVK_CUSOLVER_COMPLEX_GESVD_MAX_N)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (lwork < 0)
        return complex_gesvd_invalid_argument(
            handle, info, 13, all_pointers, pointer_count);
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;

    const size_t required_elements = complex_gesvd_workspace_elements(m, n);
    if ((size_t)lwork < required_elements)
        return complex_gesvd_invalid_argument(
            handle, info, 13, all_pointers, pointer_count);
    if (!complex_width || !real_width || (size_t)lwork > SIZE_MAX / complex_width)
        return CUSOLVER_STATUS_NOT_SUPPORTED;

    const size_t workspace_bytes = (size_t)lwork * complex_width;
    size_t a_bytes = 0;
    size_t s_bytes = (size_t)n * real_width;
    size_t u_bytes = 0;
    size_t vt_bytes = 0;
    size_t rwork_bytes = 0;
    if (m && n && !matrix_span(a, m, n, lda, complex_width, &a_bytes))
        return complex_gesvd_invalid_argument(
            handle, info, 5, all_pointers, pointer_count);
    if (n && !device_span(s, s_bytes, real_width))
        return complex_gesvd_invalid_argument(
            handle, info, 7, all_pointers, pointer_count);
    if ((jobu == 'A' && m) || (jobu == 'S' && n)) {
        const int columns = jobu == 'A' ? m : n;
        if (!matrix_span(u, m, columns, ldu, complex_width, &u_bytes))
            return complex_gesvd_invalid_argument(
                handle, info, 8, all_pointers, pointer_count);
    }
    if (n && (jobvt == 'A' || jobvt == 'S') &&
        !matrix_span(vt, n, n, ldvt, complex_width, &vt_bytes))
        return complex_gesvd_invalid_argument(
            handle, info, 10, all_pointers, pointer_count);
    if (!device_span(workspace, workspace_bytes, complex_width))
        return complex_gesvd_invalid_argument(
            handle, info, 12, all_pointers, pointer_count);
    if (rwork && n > 1) {
        rwork_bytes = (size_t)(n - 1) * real_width;
        if (!device_span(rwork, rwork_bytes, real_width))
            return complex_gesvd_invalid_argument(
                handle, info, 14, all_pointers, pointer_count);
    }

    const bool alias =
        overlaps(info, sizeof(*info), a, a_bytes) ||
        overlaps(info, sizeof(*info), s, s_bytes) ||
        overlaps(info, sizeof(*info), u, u_bytes) ||
        overlaps(info, sizeof(*info), vt, vt_bytes) ||
        overlaps(info, sizeof(*info), workspace, workspace_bytes) ||
        overlaps(info, sizeof(*info), rwork, rwork_bytes) ||
        overlaps(a, a_bytes, s, s_bytes) ||
        overlaps(a, a_bytes, u, u_bytes) ||
        overlaps(a, a_bytes, vt, vt_bytes) ||
        overlaps(a, a_bytes, workspace, workspace_bytes) ||
        overlaps(a, a_bytes, rwork, rwork_bytes) ||
        overlaps(s, s_bytes, u, u_bytes) ||
        overlaps(s, s_bytes, vt, vt_bytes) ||
        overlaps(s, s_bytes, workspace, workspace_bytes) ||
        overlaps(s, s_bytes, rwork, rwork_bytes) ||
        overlaps(u, u_bytes, vt, vt_bytes) ||
        overlaps(u, u_bytes, workspace, workspace_bytes) ||
        overlaps(u, u_bytes, rwork, rwork_bytes) ||
        overlaps(vt, vt_bytes, workspace, workspace_bytes) ||
        overlaps(vt, vt_bytes, rwork, rwork_bytes) ||
        overlaps(workspace, workspace_bytes, rwork, rwork_bytes);
    if (alias)
        return complex_gesvd_invalid_argument(
            handle, info, 5, all_pointers, pointer_count);

    const nvk_cusolver_complex_gesvd_params params = {
        .a = (uintptr_t)a,
        .s = (uintptr_t)s,
        .u = (uintptr_t)u,
        .vt = (uintptr_t)vt,
        .work = (uintptr_t)workspace,
        .rwork = (uintptr_t)rwork,
        .info = (uintptr_t)info,
        .m = (uint32_t)m,
        .n = (uint32_t)n,
        .lda = (uint32_t)lda,
        .ldu = (uint32_t)ldu,
        .ldvt = (uint32_t)ldvt,
        .jobu = (uint32_t)(unsigned char)jobu,
        .jobvt = (uint32_t)(unsigned char)jobvt,
        .reserved = 0
    };
    return launch(handle, COMPLEX_GESVD_IMAGE, kernel, 1,
                  (void *)&params);
}

cusolverStatus_t CUSOLVERAPI cusolverDnCgesvd_bufferSize(
    cusolverDnHandle_t handle, int m, int n, int *lwork)
{
    CUSOLVER_API_GUARD;
    if (!lwork)
        return CUSOLVER_STATUS_INVALID_VALUE;
    return complex_gesvd_buffer_size(handle, m, n, lwork);
}

cusolverStatus_t CUSOLVERAPI cusolverDnZgesvd_bufferSize(
    cusolverDnHandle_t handle, int m, int n, int *lwork)
{
    CUSOLVER_API_GUARD;
    if (!lwork)
        return CUSOLVER_STATUS_INVALID_VALUE;
    return complex_gesvd_buffer_size(handle, m, n, lwork);
}

cusolverStatus_t CUSOLVERAPI cusolverDnCgesvd(
    cusolverDnHandle_t handle, signed char jobu, signed char jobvt,
    int m, int n, cuComplex *a, int lda, float *s, cuComplex *u, int ldu,
    cuComplex *vt, int ldvt, cuComplex *work, int lwork, float *rwork,
    int *devInfo)
{
    CUSOLVER_API_GUARD;
    return complex_gesvd(handle, jobu, jobvt, m, n, a, lda, s, u, ldu,
                         vt, ldvt, work, lwork, rwork, sizeof(cuComplex),
                         sizeof(float), GESVD_C32, devInfo);
}

cusolverStatus_t CUSOLVERAPI cusolverDnZgesvd(
    cusolverDnHandle_t handle, signed char jobu, signed char jobvt,
    int m, int n, cuDoubleComplex *a, int lda, double *s,
    cuDoubleComplex *u, int ldu, cuDoubleComplex *vt, int ldvt,
    cuDoubleComplex *work, int lwork, double *rwork, int *devInfo)
{
    CUSOLVER_API_GUARD;
    return complex_gesvd(handle, jobu, jobvt, m, n, a, lda, s, u, ldu,
                         vt, ldvt, work, lwork, rwork,
                         sizeof(cuDoubleComplex), sizeof(double),
                         GESVD_C64, devInfo);
}

static int complex_geqrf_shape_error(int m, int n, int lda)
{
    if (m < 0)
        return 1;
    if (n < 0)
        return 2;
    if (lda < (m ? m : 1))
        return 4;
    return 0;
}

static cusolverStatus_t complex_geqrf(cusolverDnHandle_t handle, int m, int n,
                                      void *a, int lda, void *tau,
                                      size_t width, enum solver_kernel kernel,
                                      void *workspace, int lwork, int *info)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    const int argument = complex_geqrf_shape_error(m, n, lda);
    if (argument)
        return invalid_argument(handle, info, argument, a, tau, workspace);
    if (lwork < 0)
        return invalid_argument(handle, info, 7, a, tau, workspace);
    if ((size_t)lwork > SIZE_MAX / width)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;

    const int steps = m < n ? m : n;
    const size_t workspace_bytes = (size_t)lwork * width;
    size_t matrix_bytes = 0;
    size_t tau_bytes = 0;
    if (m && n && !matrix_span(a, m, n, lda, width, &matrix_bytes))
        return invalid_argument(handle, info, 3, a, tau, workspace);
    if (steps) {
        if ((size_t)steps > SIZE_MAX / width)
            return CUSOLVER_STATUS_NOT_SUPPORTED;
        tau_bytes = (size_t)steps * width;
        if (!device_span(tau, tau_bytes, width))
            return invalid_argument(handle, info, 5, a, tau, workspace);
    }
    if (!device_span(workspace, workspace_bytes, width))
        return invalid_argument(handle, info, 6, a, tau, workspace);
    if (overlaps(a, matrix_bytes, tau, tau_bytes) ||
        overlaps(info, sizeof(*info), a, matrix_bytes) ||
        overlaps(info, sizeof(*info), tau, tau_bytes) ||
        overlaps(info, sizeof(*info), workspace, workspace_bytes) ||
        overlaps(workspace, workspace_bytes, a, matrix_bytes) ||
        overlaps(workspace, workspace_bytes, tau, tau_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;

    nvk_cusolver_geqrf_params launch_params = {
        .a = (uintptr_t)a, .tau = (uintptr_t)tau, .info = (uintptr_t)info,
        .m = (uint32_t)m, .n = (uint32_t)n, .lda = (uint32_t)lda
    };
    return launch(handle, COMPLEX_QR_IMAGE, kernel, 1, &launch_params);
}

#define DEFINE_COMPLEX_GEQRF(prefix, scalar, width, kernel) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##geqrf_bufferSize( \
    cusolverDnHandle_t handle, int m, int n, scalar *a, int lda, int *lwork) \
{ \
    CUSOLVER_API_GUARD; \
    (void)a; \
    if (!lwork) \
        return CUSOLVER_STATUS_INVALID_VALUE; \
    cusolverStatus_t status = geqrf_buffer_size(handle, m, n, lda); \
    if (status == CUSOLVER_STATUS_SUCCESS) \
        *lwork = 0; \
    return status; \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##geqrf( \
    cusolverDnHandle_t handle, int m, int n, scalar *a, int lda, scalar *tau, \
    scalar *workspace, int lwork, int *info) \
{ \
    CUSOLVER_API_GUARD; \
    return complex_geqrf(handle, m, n, a, lda, tau, width, kernel, \
                         workspace, lwork, info); \
}

DEFINE_COMPLEX_GEQRF(C, cuComplex, sizeof(cuComplex), QR_C32)
DEFINE_COMPLEX_GEQRF(Z, cuDoubleComplex, sizeof(cuDoubleComplex), QR_C64)
#undef DEFINE_COMPLEX_GEQRF

static int xgeqrf_shape_error(int64_t m, int64_t n, int64_t lda)
{
    if (m < 0)
        return 2;
    if (n < 0)
        return 3;
    if (lda < (m ? m : 1))
        return 6;
    return 0;
}

static bool xgeqrf_supported_types(cudaDataType data_type_a,
                                  cudaDataType data_type_tau,
                                  cudaDataType compute_type)
{
    return (data_type_a == CUDA_R_32F && data_type_tau == CUDA_R_32F &&
            compute_type == CUDA_R_32F) ||
           (data_type_a == CUDA_R_64F && data_type_tau == CUDA_R_64F &&
            compute_type == CUDA_R_64F) ||
           (data_type_a == CUDA_C_32F && data_type_tau == CUDA_C_32F &&
            compute_type == CUDA_C_32F) ||
           (data_type_a == CUDA_C_64F && data_type_tau == CUDA_C_64F &&
            compute_type == CUDA_C_64F);
}

static size_t xgeqrf_element_width(cudaDataType data_type)
{
    switch (data_type) {
    case CUDA_R_32F: return sizeof(float);
    case CUDA_R_64F: return sizeof(double);
    case CUDA_C_32F: return sizeof(cuComplex);
    case CUDA_C_64F: return sizeof(cuDoubleComplex);
    default: return 0;
    }
}

static void xgeqrf_route(cudaDataType data_type, enum solver_image *image,
                         enum solver_kernel *kernel)
{
    switch (data_type) {
    case CUDA_R_32F: *image = QR_IMAGE; *kernel = QR_F32; break;
    case CUDA_R_64F: *image = QR_IMAGE; *kernel = QR_F64; break;
    case CUDA_C_32F: *image = COMPLEX_QR_IMAGE; *kernel = QR_C32; break;
    case CUDA_C_64F: *image = COMPLEX_QR_IMAGE; *kernel = QR_C64; break;
    default: *image = QR_IMAGE; *kernel = QR_F32; break;
    }
}

static bool xgeqrf_dimensions_supported(int64_t m, int64_t n, int64_t lda)
{
    /* The verified native QR launch ABI carries dimensions as uint32_t. */
    return (uint64_t)m <= UINT32_MAX && (uint64_t)n <= UINT32_MAX &&
           (uint64_t)lda <= UINT32_MAX;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXgeqrf_bufferSize(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m,
    int64_t n, cudaDataType data_type_a, const void *a, int64_t lda,
    cudaDataType data_type_tau, const void *tau, cudaDataType compute_type,
    size_t *device_workspace_bytes, size_t *host_workspace_bytes)
{
    CUSOLVER_API_GUARD;
    (void)a;
    (void)tau;
    if (!device_workspace_bytes || !host_workspace_bytes ||
        !valid_params(params))
        return CUSOLVER_STATUS_INVALID_VALUE;

    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (xgeqrf_shape_error(m, n, lda))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (!xgeqrf_supported_types(data_type_a, data_type_tau, compute_type))
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (!xgeqrf_dimensions_supported(m, n, lda))
        return CUSOLVER_STATUS_NOT_SUPPORTED;

    /* The shared-memory native QR kernel needs no external workspace. */
    *device_workspace_bytes = 0;
    *host_workspace_bytes = 0;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXgeqrf(
    cusolverDnHandle_t handle, cusolverDnParams_t params, int64_t m,
    int64_t n, cudaDataType data_type_a, void *a, int64_t lda,
    cudaDataType data_type_tau, void *tau, cudaDataType compute_type,
    void *device_workspace, size_t device_workspace_bytes,
    void *host_workspace, size_t host_workspace_bytes, int *info)
{
    CUSOLVER_API_GUARD;
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (!valid_params(params))
        return invalid_argument(handle, info, 1, a, tau, device_workspace);

    const int argument = xgeqrf_shape_error(m, n, lda);
    if (argument)
        return invalid_argument(handle, info, argument, a, tau,
                                device_workspace);
    if (!xgeqrf_supported_types(data_type_a, data_type_tau, compute_type))
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (!xgeqrf_dimensions_supported(m, n, lda))
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (host_workspace_bytes && !host_workspace)
        return invalid_argument(handle, info, 12, a, tau,
                                device_workspace);

    const size_t width = xgeqrf_element_width(data_type_a);
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;

    const int64_t steps = m < n ? m : n;
    size_t matrix_bytes = 0;
    size_t tau_bytes = 0;
    if (m && n && !matrix_span(a, m, n, lda, width, &matrix_bytes))
        return invalid_argument(handle, info, 5, a, tau,
                                device_workspace);
    if (steps) {
        if ((uint64_t)steps > SIZE_MAX / width)
            return CUSOLVER_STATUS_NOT_SUPPORTED;
        tau_bytes = (size_t)steps * width;
        if (!device_span(tau, tau_bytes, width))
            return invalid_argument(handle, info, 8, a, tau,
                                    device_workspace);
    }
    if (!device_span(device_workspace, device_workspace_bytes, 1))
        return invalid_argument(handle, info, 10, a, tau,
                                device_workspace);
    if (overlaps(a, matrix_bytes, tau, tau_bytes) ||
        overlaps(info, sizeof(*info), a, matrix_bytes) ||
        overlaps(info, sizeof(*info), tau, tau_bytes) ||
        overlaps(info, sizeof(*info), device_workspace,
                 device_workspace_bytes) ||
        overlaps(device_workspace, device_workspace_bytes, a, matrix_bytes) ||
        overlaps(device_workspace, device_workspace_bytes, tau, tau_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;

    /* Public generic sizes are bytes; the existing QR kernel uses none. */
    nvk_cusolver_geqrf_params launch_params = {
        .a = (uintptr_t)a,
        .tau = (uintptr_t)tau,
        .info = (uintptr_t)info,
        .m = (uint32_t)m,
        .n = (uint32_t)n,
        .lda = (uint32_t)lda
    };
    enum solver_image image;
    enum solver_kernel kernel;
    xgeqrf_route(data_type_a, &image, &kernel);
    return launch(handle, image, kernel, 1, &launch_params);
}

static int orgqr_shape_error(int m, int n, int k, int lda)
{
    if (m < 0)
        return 2;
    if (n < 0 || n > m)
        return 3;
    if (k < 0 || k > n)
        return 4;
    if (lda < (m ? m : 1))
        return 6;
    return 0;
}

static bool orgqr_workspace_elements(int m, int k, size_t *elements)
{
    if (m && (size_t)k > SIZE_MAX / (size_t)m)
        return false;
    *elements = (size_t)m * (size_t)k;
    return *elements <= INT_MAX;
}

static cusolverStatus_t orgqr_buffer_size(cusolverDnHandle_t handle,
                                          int m, int n, int k, int lda,
                                          int *lwork)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (orgqr_shape_error(m, n, k, lda))
        return CUSOLVER_STATUS_INVALID_VALUE;
    size_t elements = 0;
    if (!orgqr_workspace_elements(m, k, &elements))
        return CUSOLVER_STATUS_INVALID_VALUE;
    *lwork = (int)elements;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t orgqr(cusolverDnHandle_t handle, int m, int n, int k,
                              void *a, int lda, const void *tau,
                              void *workspace, int lwork, cudaDataType type,
                              int *info)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    const int argument = orgqr_shape_error(m, n, k, lda);
    if (argument)
        return invalid_argument(handle, info, argument, a, tau, workspace);
    if (lwork < 0)
        return invalid_argument(handle, info, 9, a, tau, workspace);

    const size_t width = scalar_width(type);
    if (!width)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;

    size_t required_elements = 0;
    if (!orgqr_workspace_elements(m, k, &required_elements) ||
        (size_t)lwork < required_elements)
        return invalid_argument(handle, info, 9, a, tau, workspace);

    size_t matrix_bytes = 0;
    size_t tau_bytes = 0;
    if (m && n && !matrix_span(a, m, n, lda, width, &matrix_bytes))
        return invalid_argument(handle, info, 5, a, tau, workspace);
    if (k) {
        tau_bytes = (size_t)k * width;
        if (!device_span(tau, tau_bytes, width))
            return invalid_argument(handle, info, 7, a, tau, workspace);
    }
    const size_t workspace_bytes = (size_t)lwork * width;
    if (!device_span(workspace, workspace_bytes, width))
        return invalid_argument(handle, info, 8, a, tau, workspace);
    if (overlaps(a, matrix_bytes, tau, tau_bytes) ||
        overlaps(info, sizeof(*info), a, matrix_bytes) ||
        overlaps(info, sizeof(*info), tau, tau_bytes) ||
        overlaps(info, sizeof(*info), workspace, workspace_bytes) ||
        overlaps(workspace, workspace_bytes, a, matrix_bytes) ||
        overlaps(workspace, workspace_bytes, tau, tau_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;

    if (required_elements) {
        nvk_cusolver_orgqr_copy_params copy_params = {
            .source = (uintptr_t)a,
            .destination = (uintptr_t)workspace,
            .rows = (uint32_t)m,
            .columns = (uint32_t)k,
            .lda = (uint32_t)lda
        };
        const unsigned int copy_blocks = (unsigned int)(
            (required_elements + NVK_CUSOLVER_ORGQR_THREADS - 1) /
            NVK_CUSOLVER_ORGQR_THREADS);
        status = launch(handle, ORGQR_IMAGE,
                        type == CUDA_R_32F ? QR_COPY_F32 : QR_COPY_F64,
                        copy_blocks, &copy_params);
        if (status != CUSOLVER_STATUS_SUCCESS)
            return status;
    }

    nvk_cusolver_orgqr_params params = {
        .a = (uintptr_t)a,
        .tau = (uintptr_t)tau,
        .reflectors = (uintptr_t)workspace,
        .info = (uintptr_t)info,
        .m = (uint32_t)m,
        .n = (uint32_t)n,
        .k = (uint32_t)k,
        .lda = (uint32_t)lda
    };
    return launch(handle, ORGQR_IMAGE,
                  type == CUDA_R_32F ? QR_ORGQR_F32 : QR_ORGQR_F64,
                  n ? (unsigned int)n : 1u, &params);
}

#define DEFINE_REAL_ORGQR(prefix, scalar, type) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##orgqr_bufferSize( \
    cusolverDnHandle_t handle, int m, int n, int k, scalar *a, int lda, \
    scalar *tau, int *lwork) \
{ \
    CUSOLVER_API_GUARD; \
    (void)a; \
    (void)tau; \
    if (!lwork) \
        return CUSOLVER_STATUS_INVALID_VALUE; \
    return orgqr_buffer_size(handle, m, n, k, lda, lwork); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##orgqr( \
    cusolverDnHandle_t handle, int m, int n, int k, scalar *a, int lda, \
    const scalar *tau, scalar *workspace, int lwork, int *info) \
{ \
    CUSOLVER_API_GUARD; \
    return orgqr(handle, m, n, k, a, lda, tau, workspace, lwork, type, info); \
}

DEFINE_REAL_ORGQR(S, float, CUDA_R_32F)
DEFINE_REAL_ORGQR(D, double, CUDA_R_64F)
#undef DEFINE_REAL_ORGQR

static cusolverStatus_t complex_ungqr(cusolverDnHandle_t handle, int m, int n,
    int k, void *a, int lda, const void *tau, size_t width,
    enum solver_kernel copy_kernel, enum solver_kernel ungqr_kernel,
    void *workspace, int lwork, int *info)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    const int argument = orgqr_shape_error(m, n, k, lda);
    if (argument)
        return invalid_argument(handle, info, argument, a, tau, workspace);
    if (lwork < 0)
        return invalid_argument(handle, info, 9, a, tau, workspace);

    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;
    size_t required_elements = 0;
    if (!orgqr_workspace_elements(m, k, &required_elements) ||
        (size_t)lwork < required_elements)
        return invalid_argument(handle, info, 9, a, tau, workspace);
    if ((size_t)lwork > SIZE_MAX / width)
        return CUSOLVER_STATUS_NOT_SUPPORTED;

    size_t matrix_bytes = 0;
    size_t tau_bytes = 0;
    if (m && n && !matrix_span(a, m, n, lda, width, &matrix_bytes))
        return invalid_argument(handle, info, 5, a, tau, workspace);
    if (k) {
        if ((size_t)k > SIZE_MAX / width)
            return CUSOLVER_STATUS_NOT_SUPPORTED;
        tau_bytes = (size_t)k * width;
        if (!device_span(tau, tau_bytes, width))
            return invalid_argument(handle, info, 7, a, tau, workspace);
    }
    const size_t workspace_bytes = (size_t)lwork * width;
    if (!device_span(workspace, workspace_bytes, width))
        return invalid_argument(handle, info, 8, a, tau, workspace);
    if (overlaps(a, matrix_bytes, tau, tau_bytes) ||
        overlaps(info, sizeof(*info), a, matrix_bytes) ||
        overlaps(info, sizeof(*info), tau, tau_bytes) ||
        overlaps(info, sizeof(*info), workspace, workspace_bytes) ||
        overlaps(workspace, workspace_bytes, a, matrix_bytes) ||
        overlaps(workspace, workspace_bytes, tau, tau_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;

    if (required_elements) {
        nvk_cusolver_orgqr_copy_params copy_params = {
            .source = (uintptr_t)a,
            .destination = (uintptr_t)workspace,
            .rows = (uint32_t)m,
            .columns = (uint32_t)k,
            .lda = (uint32_t)lda
        };
        const unsigned int copy_blocks = (unsigned int)(
            (required_elements + NVK_CUSOLVER_ORGQR_THREADS - 1) /
            NVK_CUSOLVER_ORGQR_THREADS);
        status = launch(handle, COMPLEX_ORGQR_IMAGE, copy_kernel,
                        copy_blocks, &copy_params);
        if (status != CUSOLVER_STATUS_SUCCESS)
            return status;
    }

    nvk_cusolver_orgqr_params params = {
        .a = (uintptr_t)a,
        .tau = (uintptr_t)tau,
        .reflectors = (uintptr_t)workspace,
        .info = (uintptr_t)info,
        .m = (uint32_t)m,
        .n = (uint32_t)n,
        .k = (uint32_t)k,
        .lda = (uint32_t)lda
    };
    return launch(handle, COMPLEX_ORGQR_IMAGE, ungqr_kernel,
                  n ? (unsigned int)n : 1u, &params);
}

#define DEFINE_COMPLEX_UNGQR(prefix, scalar, width, copy_kernel, ungqr_kernel) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##ungqr_bufferSize( \
    cusolverDnHandle_t handle, int m, int n, int k, const scalar *a, int lda, \
    const scalar *tau, int *lwork) \
{ \
    CUSOLVER_API_GUARD; \
    (void)a; \
    (void)tau; \
    if (!lwork) \
        return CUSOLVER_STATUS_INVALID_VALUE; \
    return orgqr_buffer_size(handle, m, n, k, lda, lwork); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##ungqr( \
    cusolverDnHandle_t handle, int m, int n, int k, scalar *a, int lda, \
    const scalar *tau, scalar *workspace, int lwork, int *info) \
{ \
    CUSOLVER_API_GUARD; \
    return complex_ungqr(handle, m, n, k, a, lda, tau, width, copy_kernel, \
                         ungqr_kernel, workspace, lwork, info); \
}

DEFINE_COMPLEX_UNGQR(C, cuComplex, sizeof(cuComplex), QR_COPY_C32, QR_UNGQR_C32)
DEFINE_COMPLEX_UNGQR(Z, cuDoubleComplex, sizeof(cuDoubleComplex), QR_COPY_C64,
                     QR_UNGQR_C64)
#undef DEFINE_COMPLEX_UNGQR

static int ormqr_shape_error(cublasSideMode_t side, cublasOperation_t trans,
                             int m, int n, int k, int lda, int ldc)
{
    if (side != CUBLAS_SIDE_LEFT && side != CUBLAS_SIDE_RIGHT)
        return 2;
    if (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C)
        return 3;
    if (m < 0)
        return 4;
    if (n < 0)
        return 5;
    const int nq = side == CUBLAS_SIDE_LEFT ? m : n;
    if (k < 0 || k > nq)
        return 6;
    if (lda < (nq ? nq : 1))
        return 8;
    if (ldc < (m ? m : 1))
        return 11;
    return 0;
}

static bool ormqr_separate_info(int *info, const void *a, const void *tau,
                                const void *c, const void *workspace)
{
    CUdeviceptr base;
    size_t size;
    if (!device_span(info, sizeof(*info), _Alignof(int)) ||
        cuMemGetAddressRange_v2(&base, &size, (uintptr_t)info) != CUDA_SUCCESS)
        return false;
    const void *inputs[] = {a, tau, c, workspace};
    for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); ++i) {
        if (inputs[i] && overlaps((void *)(uintptr_t)base, size, inputs[i], 1))
            return false;
    }
    return true;
}

static cusolverStatus_t ormqr_invalid_argument(cusolverDnHandle_t handle,
                                               int *info, int position,
                                               const void *a, const void *tau,
                                               const void *c, const void *workspace,
                                               cudaDataType type)
{
    if (ormqr_separate_info(info, a, tau, c, workspace)) {
        cusolverStatus_t status;
        nvk_cusolver_ormqr_params info_params = {
            .info = (uintptr_t)info,
            .info_value = (uint32_t)-position
        };
        const enum solver_kernel kernel = type == CUDA_R_32F
            ? QR_ORMQR_F32 : QR_ORMQR_F64;
        status = launch(handle, ORMQR_IMAGE, kernel, 1, &info_params);
        if (status != CUSOLVER_STATUS_SUCCESS)
            (void)write_info(handle, info, -position);
    }
    return CUSOLVER_STATUS_INVALID_VALUE;
}

static cusolverStatus_t ormqr_buffer_size(cusolverDnHandle_t handle,
                                          cublasSideMode_t side,
                                          cublasOperation_t trans,
                                          int m, int n, int k, int lda, int ldc,
                                          int *lwork)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (ormqr_shape_error(side, trans, m, n, k, lda, ldc))
        return CUSOLVER_STATUS_INVALID_VALUE;
    *lwork = 0;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t ormqr(cusolverDnHandle_t handle,
                              cublasSideMode_t side, cublasOperation_t trans,
                              int m, int n, int k,
                              const void *a, int lda, const void *tau,
                              void *c, int ldc, void *workspace, int lwork,
                              cudaDataType type, int *info)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    const int argument = ormqr_shape_error(side, trans, m, n, k, lda, ldc);
    if (argument)
        return ormqr_invalid_argument(handle, info, argument, a, tau, c, workspace, type);
    if (lwork < 0)
        return ormqr_invalid_argument(handle, info, 13, a, tau, c, workspace, type);

    const size_t width = scalar_width(type);
    if (!width)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;

    size_t a_bytes = 0;
    size_t tau_bytes = 0;
    size_t c_bytes = 0;
    const int nq = side == CUBLAS_SIDE_LEFT ? m : n;
    const bool quick_return = m == 0 || n == 0 || k == 0;
    if (m && n && !matrix_span(c, m, n, ldc, width, &c_bytes))
        return ormqr_invalid_argument(handle, info, 10, a, tau, c, workspace, type);
    if (!quick_return) {
        if (!matrix_span(a, nq, k, lda, width, &a_bytes))
            return ormqr_invalid_argument(handle, info, 7, a, tau, c, workspace, type);
        tau_bytes = (size_t)k * width;
        if (!device_span(tau, tau_bytes, width))
            return ormqr_invalid_argument(handle, info, 9, a, tau, c, workspace, type);
    }
    const size_t workspace_bytes = (size_t)lwork * width;
    if (!device_span(workspace, workspace_bytes, width))
        return ormqr_invalid_argument(handle, info, 12, a, tau, c, workspace, type);
    if (overlaps(a, a_bytes, tau, tau_bytes) ||
        overlaps(a, a_bytes, c, c_bytes) ||
        overlaps(tau, tau_bytes, c, c_bytes) ||
        overlaps(info, sizeof(*info), a, a_bytes) ||
        overlaps(info, sizeof(*info), tau, tau_bytes) ||
        overlaps(info, sizeof(*info), c, c_bytes) ||
        overlaps(info, sizeof(*info), workspace, workspace_bytes) ||
        overlaps(workspace, workspace_bytes, a, a_bytes) ||
        overlaps(workspace, workspace_bytes, tau, tau_bytes) ||
        overlaps(workspace, workspace_bytes, c, c_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;

    nvk_cusolver_ormqr_params launch_params = {
        .a = (uintptr_t)a,
        .tau = (uintptr_t)tau,
        .c = (uintptr_t)c,
        .info = (uintptr_t)info,
        .m = (uint32_t)m,
        .n = (uint32_t)n,
        .k = (uint32_t)k,
        .lda = (uint32_t)lda,
        .ldc = (uint32_t)ldc,
        .side = (uint32_t)side,
        .trans = (uint32_t)trans
    };
    const unsigned int vector_count = side == CUBLAS_SIDE_LEFT
        ? (n ? (unsigned int)n : 1u) : (m ? (unsigned int)m : 1u);
    return launch(handle, ORMQR_IMAGE,
                  type == CUDA_R_32F ? QR_ORMQR_F32 : QR_ORMQR_F64,
                  vector_count, &launch_params);
}

#define DEFINE_REAL_ORMQR(prefix, scalar, type) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##ormqr_bufferSize( \
    cusolverDnHandle_t handle, cublasSideMode_t side, cublasOperation_t trans, \
    int m, int n, int k, const scalar *a, int lda, const scalar *tau, \
    const scalar *c, int ldc, int *lwork) \
{ \
    CUSOLVER_API_GUARD; \
    (void)a; \
    (void)tau; \
    (void)c; \
    if (!lwork) \
        return CUSOLVER_STATUS_INVALID_VALUE; \
    return ormqr_buffer_size(handle, side, trans, m, n, k, lda, ldc, lwork); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##ormqr( \
    cusolverDnHandle_t handle, cublasSideMode_t side, cublasOperation_t trans, \
    int m, int n, int k, const scalar *a, int lda, const scalar *tau, \
    scalar *c, int ldc, scalar *workspace, int lwork, int *info) \
{ \
    CUSOLVER_API_GUARD; \
    return ormqr(handle, side, trans, m, n, k, a, lda, tau, c, ldc, \
                 workspace, lwork, type, info); \
}

DEFINE_REAL_ORMQR(S, float, CUDA_R_32F)
DEFINE_REAL_ORMQR(D, double, CUDA_R_64F)
#undef DEFINE_REAL_ORMQR

static cusolverStatus_t complex_unmqr_invalid_argument(
    cusolverDnHandle_t handle, int *info, int position,
    const void *a, const void *tau, const void *c, const void *workspace,
    enum solver_kernel kernel)
{
    if (ormqr_separate_info(info, a, tau, c, workspace)) {
        nvk_cusolver_complex_unmqr_params info_params = {
            .info = (uintptr_t)info,
            .info_value = (uint32_t)-position
        };
        cusolverStatus_t status = launch(handle, COMPLEX_UNMQR_IMAGE,
                                         kernel, 1, &info_params);
        if (status != CUSOLVER_STATUS_SUCCESS)
            (void)write_info(handle, info, -position);
    }
    return CUSOLVER_STATUS_INVALID_VALUE;
}

static cusolverStatus_t complex_unmqr_buffer_size(
    cusolverDnHandle_t handle, cublasSideMode_t side,
    cublasOperation_t trans, int m, int n, int k,
    int lda, int ldc, int *lwork)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (ormqr_shape_error(side, trans, m, n, k, lda, ldc))
        return CUSOLVER_STATUS_INVALID_VALUE;
    *lwork = 0;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t complex_unmqr(
    cusolverDnHandle_t handle, cublasSideMode_t side, cublasOperation_t trans,
    int m, int n, int k, const void *a, int lda, const void *tau,
    void *c, int ldc, void *workspace, int lwork, size_t width,
    enum solver_kernel kernel, int *info)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    const int argument = ormqr_shape_error(side, trans, m, n, k, lda, ldc);
    if (argument)
        return complex_unmqr_invalid_argument(handle, info, argument,
            a, tau, c, workspace, kernel);
    if (lwork < 0)
        return complex_unmqr_invalid_argument(handle, info, 13,
            a, tau, c, workspace, kernel);
    if (!width)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (!device_span(info, sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;

    size_t a_bytes = 0;
    size_t tau_bytes = 0;
    size_t c_bytes = 0;
    const int nq = side == CUBLAS_SIDE_LEFT ? m : n;
    const bool quick_return = m == 0 || n == 0 || k == 0;
    if (m && n && !matrix_span(c, m, n, ldc, width, &c_bytes))
        return complex_unmqr_invalid_argument(handle, info, 10,
            a, tau, c, workspace, kernel);
    if (!quick_return) {
        if (!matrix_span(a, nq, k, lda, width, &a_bytes))
            return complex_unmqr_invalid_argument(handle, info, 7,
                a, tau, c, workspace, kernel);
        tau_bytes = (size_t)k * width;
        if (!device_span(tau, tau_bytes, width))
            return complex_unmqr_invalid_argument(handle, info, 9,
                a, tau, c, workspace, kernel);
    }

    const size_t workspace_bytes = (size_t)lwork * width;
    if (!device_span(workspace, workspace_bytes, width))
        return complex_unmqr_invalid_argument(handle, info, 12,
            a, tau, c, workspace, kernel);
    if (overlaps(a, a_bytes, tau, tau_bytes) ||
        overlaps(a, a_bytes, c, c_bytes) ||
        overlaps(tau, tau_bytes, c, c_bytes) ||
        overlaps(info, sizeof(*info), a, a_bytes) ||
        overlaps(info, sizeof(*info), tau, tau_bytes) ||
        overlaps(info, sizeof(*info), c, c_bytes) ||
        overlaps(info, sizeof(*info), workspace, workspace_bytes) ||
        overlaps(workspace, workspace_bytes, a, a_bytes) ||
        overlaps(workspace, workspace_bytes, tau, tau_bytes) ||
        overlaps(workspace, workspace_bytes, c, c_bytes))
        return CUSOLVER_STATUS_INVALID_VALUE;

    nvk_cusolver_complex_unmqr_params params = {
        .a = (uintptr_t)a,
        .tau = (uintptr_t)tau,
        .c = (uintptr_t)c,
        .info = (uintptr_t)info,
        .m = (uint32_t)m,
        .n = (uint32_t)n,
        .k = (uint32_t)k,
        .lda = (uint32_t)lda,
        .ldc = (uint32_t)ldc,
        .side = (uint32_t)side,
        .trans = (uint32_t)trans
    };
    const unsigned int vector_count = side == CUBLAS_SIDE_LEFT
        ? (n ? (unsigned int)n : 1u) : (m ? (unsigned int)m : 1u);
    return launch(handle, COMPLEX_UNMQR_IMAGE, kernel, vector_count, &params);
}

#define DEFINE_COMPLEX_UNMQR(prefix, scalar, width, kernel) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##unmqr_bufferSize( \
    cusolverDnHandle_t handle, cublasSideMode_t side, cublasOperation_t trans, \
    int m, int n, int k, const scalar *a, int lda, const scalar *tau, \
    const scalar *c, int ldc, int *lwork) \
{ \
    CUSOLVER_API_GUARD; \
    (void)a; \
    (void)tau; \
    (void)c; \
    if (!lwork) \
        return CUSOLVER_STATUS_INVALID_VALUE; \
    return complex_unmqr_buffer_size(handle, side, trans, m, n, k, lda, ldc, lwork); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##unmqr( \
    cusolverDnHandle_t handle, cublasSideMode_t side, cublasOperation_t trans, \
    int m, int n, int k, const scalar *a, int lda, const scalar *tau, \
    scalar *c, int ldc, scalar *workspace, int lwork, int *info) \
{ \
    CUSOLVER_API_GUARD; \
    return complex_unmqr(handle, side, trans, m, n, k, a, lda, tau, c, ldc, \
        workspace, lwork, width, kernel, info); \
}

DEFINE_COMPLEX_UNMQR(C, cuComplex, sizeof(cuComplex), QR_UNMQR_C32)
DEFINE_COMPLEX_UNMQR(Z, cuDoubleComplex, sizeof(cuDoubleComplex), QR_UNMQR_C64)
#undef DEFINE_COMPLEX_UNMQR

static int gesvda_shape_error(cusolverEigMode_t jobz, int rank, int m, int n,
                              int lda, long long stride_a, long long stride_s,
                              int ldu, long long stride_u, int ldv,
                              long long stride_v, int batch_size)
{
    if (jobz != CUSOLVER_EIG_MODE_NOVECTOR &&
        jobz != CUSOLVER_EIG_MODE_VECTOR)
        return 1;
    if (rank < 1 || rank > n)
        return 2;
    if (m < 1)
        return 3;
    if (n < 1 || m < n || n > 32768)
        return 4;
    if (lda < m)
        return 6;
    if (stride_a < 0 || (uint64_t)stride_a < (uint64_t)lda * (uint64_t)n)
        return 7;
    if (stride_s < rank)
        return 9;
    if (ldu < m)
        return 11;
    if (stride_u < 0 || (uint64_t)stride_u < (uint64_t)ldu * (uint64_t)rank)
        return 12;
    if (ldv < n)
        return 14;
    if (stride_v < 0 || (uint64_t)stride_v < (uint64_t)ldv * (uint64_t)rank)
        return 15;
    if (batch_size < 1)
        return 20;
    if ((uint64_t)stride_a > (uint64_t)INT32_MAX / (uint64_t)batch_size)
        return 7;
    if ((uint64_t)stride_s > (uint64_t)INT32_MAX / (uint64_t)batch_size)
        return 9;
    if ((uint64_t)stride_u > (uint64_t)INT32_MAX / (uint64_t)batch_size)
        return 12;
    if ((uint64_t)stride_v > (uint64_t)INT32_MAX / (uint64_t)batch_size)
        return 15;
    return 0;
}

static bool gesvda_workspace_layout(int m, int n, int batch_size,
                                    size_t scalar_width, size_t *per_batch,
                                    size_t *residual_offset, int *lwork)
{
    if (m < 1 || n < 1 || batch_size < 1 || !scalar_width)
        return false;
    const uint64_t mn = (uint64_t)m * (uint64_t)n;
    const uint64_t nn = (uint64_t)n * (uint64_t)n;
    if (mn > SIZE_MAX || nn > SIZE_MAX || mn > SIZE_MAX - nn ||
        mn + nn > SIZE_MAX - (uint64_t)n)
        return false;
    const uint64_t each = mn + nn + (uint64_t)n;
    if (each > SIZE_MAX / (uint64_t)batch_size)
        return false;
    const uint64_t all = each * (uint64_t)batch_size;
    if (all > SIZE_MAX / scalar_width)
        return false;
    const uint64_t base_bytes = all * scalar_width;
    if (base_bytes > SIZE_MAX - 7)
        return false;
    const uint64_t aligned_bytes = (base_bytes + 7) & ~(uint64_t)7;
    if ((uint64_t)batch_size > (SIZE_MAX - aligned_bytes) / sizeof(double))
        return false;
    const uint64_t total_bytes = aligned_bytes +
                                 (uint64_t)batch_size * sizeof(double);
    const uint64_t elements = total_bytes / scalar_width +
                              (total_bytes % scalar_width != 0);
    if (elements > INT_MAX)
        return false;
    *per_batch = (size_t)each;
    *residual_offset = (size_t)aligned_bytes;
    *lwork = (int)elements;
    return true;
}

static cusolverStatus_t gesvda_query(cusolverEigMode_t jobz, int rank,
                                     int m, int n, int lda, long long stride_a,
                                     long long stride_s, int ldu,
                                     long long stride_u, int ldv,
                                     long long stride_v, int batch_size,
                                     size_t scalar_width, int *lwork,
                                     size_t *per_batch,
                                     size_t *residual_offset)
{
    if (!lwork)
        return CUSOLVER_STATUS_INVALID_VALUE;
    const int argument = gesvda_shape_error(jobz, rank, m, n, lda, stride_a,
                                            stride_s, ldu, stride_u, ldv,
                                            stride_v, batch_size);
    if (argument)
        return CUSOLVER_STATUS_INVALID_VALUE;
    size_t ignored_per_batch, ignored_offset;
    if (!per_batch)
        per_batch = &ignored_per_batch;
    if (!residual_offset)
        residual_offset = &ignored_offset;
    if (!gesvda_workspace_layout(m, n, batch_size, scalar_width,
                                 per_batch, residual_offset, lwork))
        return CUSOLVER_STATUS_INVALID_VALUE;
    return CUSOLVER_STATUS_SUCCESS;
}

static bool gesvda_device_batch_span(const void *pointer, long long stride,
                                    int batch_size, size_t scalar_width,
                                    size_t *bytes)
{
    if (!pointer || stride < 0 || batch_size < 1 ||
        (uint64_t)stride > SIZE_MAX / (uint64_t)batch_size)
        return false;
    const uint64_t elements = (uint64_t)stride * (uint64_t)batch_size;
    if (elements > SIZE_MAX / scalar_width)
        return false;
    *bytes = (size_t)elements * scalar_width;
    return device_span(pointer, *bytes, scalar_width);
}

static cusolverStatus_t gesvda_solve(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int rank, int m, int n,
    const void *a, int lda, long long stride_a, void *s, long long stride_s,
    void *u, int ldu, long long stride_u, void *v, int ldv,
    long long stride_v, void *work, int lwork, int *info, double *host_residual,
    int batch_size, size_t scalar_width, size_t real_width,
    enum solver_kernel kernel)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (!info)
        return CUSOLVER_STATUS_INVALID_VALUE;
    const int argument = gesvda_shape_error(jobz, rank, m, n, lda, stride_a,
                                            stride_s, ldu, stride_u, ldv,
                                            stride_v, batch_size);
    if (argument)
        return invalid_argument(handle, info, argument, a, s, work);
    if (!a)
        return invalid_argument(handle, info, 5, a, s, work);
    if (!s)
        return invalid_argument(handle, info, 8, a, s, work);
    const bool vectors = jobz == CUSOLVER_EIG_MODE_VECTOR;
    if (vectors && !u)
        return invalid_argument(handle, info, 10, a, s, work);
    if (vectors && !v)
        return invalid_argument(handle, info, 13, a, s, work);
    if (!work)
        return invalid_argument(handle, info, 16, a, s, work);
    size_t workspace_per_batch, residual_offset;
    int required_lwork;
    status = gesvda_query(jobz, rank, m, n, lda, stride_a, stride_s,
                          ldu, stride_u, ldv, stride_v, batch_size,
                          scalar_width, &required_lwork, &workspace_per_batch,
                          &residual_offset);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (lwork < required_lwork)
        return invalid_argument(handle, info, 17, a, s, work);

    size_t a_bytes, s_bytes, u_bytes = 0, v_bytes = 0;
    if (!gesvda_device_batch_span(a, stride_a, batch_size, scalar_width,
                                  &a_bytes))
        return invalid_argument(handle, info, 5, a, s, work);
    (void)a_bytes;
    if (!gesvda_device_batch_span(s, stride_s, batch_size, real_width,
                                  &s_bytes))
        return invalid_argument(handle, info, 8, a, s, work);
    (void)s_bytes;
    if (vectors && (!gesvda_device_batch_span(u, stride_u, batch_size,
                                               scalar_width, &u_bytes) ||
                    !gesvda_device_batch_span(v, stride_v, batch_size,
                                               scalar_width, &v_bytes)))
        return invalid_argument(handle, info, 10, a, s, work);
    (void)u_bytes;
    (void)v_bytes;
    if ((size_t)lwork > SIZE_MAX / scalar_width ||
        !device_span(work, (size_t)lwork * scalar_width, scalar_width))
        return invalid_argument(handle, info, 16, a, s, work);
    if (!device_span(info, (size_t)batch_size * sizeof(*info), _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;

    const uint64_t residual_address = (uint64_t)(uintptr_t)work +
                                      (uint64_t)residual_offset;
    nvk_cusolver_gesvda_params params = {
        .a = (uintptr_t)a,
        .s = (uintptr_t)s,
        .u = (uintptr_t)u,
        .v = (uintptr_t)v,
        .work = (uintptr_t)work,
        .info = (uintptr_t)info,
        .residual = residual_address,
        .stride_a = (uint64_t)stride_a,
        .stride_s = (uint64_t)stride_s,
        .stride_u = (uint64_t)stride_u,
        .stride_v = (uint64_t)stride_v,
        .workspace_per_batch = workspace_per_batch,
        .m = (uint32_t)m,
        .n = (uint32_t)n,
        .rank = (uint32_t)rank,
        .lda = (uint32_t)lda,
        .ldu = (uint32_t)ldu,
        .ldv = (uint32_t)ldv,
        .batch_size = (uint32_t)batch_size,
        .jobz = vectors,
        .compute_residual = host_residual != NULL
    };
    status = launch(handle, GESVDA_IMAGE, kernel, (unsigned int)batch_size,
                    &params);
    if (status != CUSOLVER_STATUS_SUCCESS || !host_residual)
        return status;
    if (cudaStreamSynchronize((cudaStream_t)handle->stream) != cudaSuccess ||
        cudaMemcpy(host_residual, (const void *)(uintptr_t)residual_address,
                   (size_t)batch_size * sizeof(*host_residual),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
        return CUSOLVER_STATUS_EXECUTION_FAILED;
    return CUSOLVER_STATUS_SUCCESS;
}

#define DEFINE_GESVDA(prefix, scalar, real_scalar, width, real_width, kernel) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##gesvdaStridedBatched_bufferSize( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int rank, int m, int n, \
    const scalar *a, int lda, long long stride_a, const real_scalar *s, \
    long long stride_s, const scalar *u, int ldu, long long stride_u, \
    const scalar *v, int ldv, long long stride_v, int *lwork, int batch_size) \
{ \
    CUSOLVER_API_GUARD; \
    (void)a; (void)s; (void)u; (void)v; \
    cusolverStatus_t status = validate_handle(handle); \
    if (status != CUSOLVER_STATUS_SUCCESS) return status; \
    return gesvda_query(jobz, rank, m, n, lda, stride_a, stride_s, ldu, \
        stride_u, ldv, stride_v, batch_size, width, lwork, NULL, NULL); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##gesvdaStridedBatched( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int rank, int m, int n, \
    const scalar *a, int lda, long long stride_a, real_scalar *s, \
    long long stride_s, scalar *u, int ldu, long long stride_u, scalar *v, \
    int ldv, long long stride_v, scalar *work, int lwork, int *info, \
    double *host_residual, int batch_size) \
{ \
    CUSOLVER_API_GUARD; \
    return gesvda_solve(handle, jobz, rank, m, n, a, lda, stride_a, s, \
        stride_s, u, ldu, stride_u, v, ldv, stride_v, work, lwork, info, \
        host_residual, batch_size, width, real_width, kernel); \
}

DEFINE_GESVDA(S, float, float, sizeof(float), sizeof(float), GESVDA_S32)
DEFINE_GESVDA(D, double, double, sizeof(double), sizeof(double), GESVDA_S64)
DEFINE_GESVDA(C, cuComplex, float, sizeof(cuComplex), sizeof(float), GESVDA_C32)
DEFINE_GESVDA(Z, cuDoubleComplex, double, sizeof(cuDoubleComplex), sizeof(double),
              GESVDA_C64)
#undef DEFINE_GESVDA
