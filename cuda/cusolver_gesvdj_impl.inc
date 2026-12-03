/* Separable legacy gesvdj API implementation. Included from cusolver_api.c
   so it can use the driver's existing context, memory, and launch helpers. */
struct gesvdjInfo {
    struct gesvdjInfo *next;
    double tolerance;
    int tolerance_set;
    int max_sweeps;
    int sort_svd;
    CUcontext device_context;
    CUstream device_stream;
    unsigned long long device_context_id;
    CUdeviceptr device_residual;
    CUdeviceptr device_sweeps;
    int last_was_batched;
};

static gesvdjInfo_t gesvdj_infos;
static pthread_mutex_t gesvdj_infos_lock = PTHREAD_MUTEX_INITIALIZER;

static gesvdjInfo_t *gesvdj_info_link(gesvdjInfo_t candidate)
{
    gesvdjInfo_t *link = &gesvdj_infos;
    while (*link && *link != candidate)
        link = &(*link)->next;
    return link;
}

static bool valid_gesvdj_info(gesvdjInfo_t info)
{
    pthread_mutex_lock(&gesvdj_infos_lock);
    const bool valid = *gesvdj_info_link(info) != NULL;
    pthread_mutex_unlock(&gesvdj_infos_lock);
    return valid;
}

cusolverStatus_t CUSOLVERAPI cusolverDnCreateGesvdjInfo(gesvdjInfo_t *out)
{
    CUSOLVER_API_GUARD;
    if (!out)
        return CUSOLVER_STATUS_INVALID_VALUE;
    *out = NULL;
    gesvdjInfo_t info = calloc(1, sizeof(*info));
    if (!info)
        return CUSOLVER_STATUS_ALLOC_FAILED;
    info->max_sweeps = 100;
    info->sort_svd = 1;
    pthread_mutex_lock(&gesvdj_infos_lock);
    info->next = gesvdj_infos;
    gesvdj_infos = info;
    pthread_mutex_unlock(&gesvdj_infos_lock);
    *out = info;
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnDestroyGesvdjInfo(gesvdjInfo_t info)
{
    CUSOLVER_API_GUARD;
    pthread_mutex_lock(&gesvdj_infos_lock);
    gesvdjInfo_t *link = gesvdj_info_link(info);
    gesvdjInfo_t found = *link;
    if (!found) {
        pthread_mutex_unlock(&gesvdj_infos_lock);
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    if (found->device_context) {
        CUcontext current;
        unsigned long long context_id;
        if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
            current != found->device_context ||
            cuCtxGetId(current, &context_id) != CUDA_SUCCESS ||
            context_id != found->device_context_id) {
            pthread_mutex_unlock(&gesvdj_infos_lock);
            return CUSOLVER_STATUS_INVALID_VALUE;
        }
        CUresult result = cuStreamSynchronize(found->device_stream);
        if (result != CUDA_SUCCESS) {
            pthread_mutex_unlock(&gesvdj_infos_lock);
            return from_driver(result);
        }
        if (found->device_residual) {
            result = cuMemFree_v2(found->device_residual);
            if (result != CUDA_SUCCESS) {
                pthread_mutex_unlock(&gesvdj_infos_lock);
                return from_driver(result);
            }
            found->device_residual = 0;
        }
        if (found->device_sweeps) {
            result = cuMemFree_v2(found->device_sweeps);
            if (result != CUDA_SUCCESS) {
                pthread_mutex_unlock(&gesvdj_infos_lock);
                return from_driver(result);
            }
            found->device_sweeps = 0;
        }
    }
    *link = found->next;
    pthread_mutex_unlock(&gesvdj_infos_lock);
    free(found);
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXgesvdjSetTolerance(
    gesvdjInfo_t info, double tolerance)
{
    CUSOLVER_API_GUARD;
    if (!isfinite(tolerance) || tolerance < 0.0)
        return CUSOLVER_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&gesvdj_infos_lock);
    if (!*gesvdj_info_link(info)) {
        pthread_mutex_unlock(&gesvdj_infos_lock);
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    info->tolerance = tolerance;
    info->tolerance_set = 1;
    pthread_mutex_unlock(&gesvdj_infos_lock);
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXgesvdjSetMaxSweeps(
    gesvdjInfo_t info, int max_sweeps)
{
    CUSOLVER_API_GUARD;
    if (max_sweeps < 0)
        return CUSOLVER_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&gesvdj_infos_lock);
    if (!*gesvdj_info_link(info)) {
        pthread_mutex_unlock(&gesvdj_infos_lock);
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    info->max_sweeps = max_sweeps;
    pthread_mutex_unlock(&gesvdj_infos_lock);
    return CUSOLVER_STATUS_SUCCESS;
}

cusolverStatus_t CUSOLVERAPI cusolverDnXgesvdjSetSortEig(
    gesvdjInfo_t info, int sort_svd)
{
    CUSOLVER_API_GUARD;
    if (sort_svd != 0 && sort_svd != 1)
        return CUSOLVER_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&gesvdj_infos_lock);
    if (!*gesvdj_info_link(info)) {
        pthread_mutex_unlock(&gesvdj_infos_lock);
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    info->sort_svd = sort_svd;
    pthread_mutex_unlock(&gesvdj_infos_lock);
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t ensure_gesvdj_outputs(cusolverDnHandle_t handle,
                                               gesvdjInfo_t info)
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
    if (info->device_context && info->device_stream != handle->stream) {
        CUresult result = cuStreamSynchronize(info->device_stream);
        if (result != CUDA_SUCCESS)
            return from_driver(result);
    }

    CUdeviceptr residual = info->device_residual;
    CUdeviceptr sweeps = info->device_sweeps;
    const bool allocated_residual = !residual;
    const bool allocated_sweeps = !sweeps;
    if (!residual) {
        CUresult result = cuMemAlloc_v2(&residual, sizeof(double));
        if (result != CUDA_SUCCESS)
            return from_driver(result);
    }
    if (!sweeps) {
        CUresult result = cuMemAlloc_v2(&sweeps, sizeof(int32_t));
        if (result != CUDA_SUCCESS) {
            if (allocated_residual)
                (void)cuMemFree_v2(residual);
            return from_driver(result);
        }
    }
    if (allocated_residual) {
        const double zero = 0.0;
        CUresult result = cuMemcpyHtoD_v2(residual, &zero, sizeof(zero));
        if (result != CUDA_SUCCESS) {
            if (allocated_sweeps)
                (void)cuMemFree_v2(sweeps);
            (void)cuMemFree_v2(residual);
            return from_driver(result);
        }
    }
    if (allocated_sweeps) {
        const int32_t zero = 0;
        CUresult result = cuMemcpyHtoD_v2(sweeps, &zero, sizeof(zero));
        if (result != CUDA_SUCCESS) {
            if (allocated_residual)
                (void)cuMemFree_v2(residual);
            (void)cuMemFree_v2(sweeps);
            return from_driver(result);
        }
    }
    info->device_context = current;
    info->device_stream = handle->stream;
    info->device_context_id = context_id;
    info->device_residual = residual;
    info->device_sweeps = sweeps;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t gesvdj_get_output(cusolverDnHandle_t handle,
                                           gesvdjInfo_t info, void *out,
                                           bool residual)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (!out)
        return CUSOLVER_STATUS_INVALID_VALUE;
    pthread_mutex_lock(&gesvdj_infos_lock);
    if (!*gesvdj_info_link(info)) {
        pthread_mutex_unlock(&gesvdj_infos_lock);
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    if (info->last_was_batched) {
        pthread_mutex_unlock(&gesvdj_infos_lock);
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    }
    if (!info->device_context) {
        if (residual)
            *(double *)out = 0.0;
        else
            *(int *)out = 0;
        pthread_mutex_unlock(&gesvdj_infos_lock);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (handle->context != info->device_context ||
        handle->context_id != info->device_context_id) {
        pthread_mutex_unlock(&gesvdj_infos_lock);
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    CUresult result = cuStreamSynchronize(handle->stream);
    if (result == CUDA_SUCCESS) {
        result = residual ?
            cuMemcpyDtoH(out, info->device_residual, sizeof(double)) :
            cuMemcpyDtoH(out, info->device_sweeps, sizeof(int32_t));
    }
    pthread_mutex_unlock(&gesvdj_infos_lock);
    return from_driver(result);
}

cusolverStatus_t CUSOLVERAPI cusolverDnXgesvdjGetResidual(
    cusolverDnHandle_t handle, gesvdjInfo_t info, double *residual)
{
    CUSOLVER_API_GUARD;
    return gesvdj_get_output(handle, info, residual, true);
}

cusolverStatus_t CUSOLVERAPI cusolverDnXgesvdjGetSweeps(
    cusolverDnHandle_t handle, gesvdjInfo_t info, int *executed_sweeps)
{
    CUSOLVER_API_GUARD;
    return gesvdj_get_output(handle, info, executed_sweeps, false);
}

struct gesvdj_config {
    double tolerance;
    int tolerance_set;
    int max_sweeps;
    int sort_svd;
    CUdeviceptr residual;
    CUdeviceptr sweeps;
};

static cusolverStatus_t gesvdj_snapshot_locked(cusolverDnHandle_t handle,
                                               gesvdjInfo_t info, bool outputs,
                                               struct gesvdj_config *config)
{
    if (!*gesvdj_info_link(info)) {
        return CUSOLVER_STATUS_INVALID_VALUE;
    }
    cusolverStatus_t status = outputs ? ensure_gesvdj_outputs(handle, info) :
                                        CUSOLVER_STATUS_SUCCESS;
    if (status == CUSOLVER_STATUS_SUCCESS) {
        config->tolerance = info->tolerance;
        config->tolerance_set = info->tolerance_set;
        config->max_sweeps = info->max_sweeps;
        config->sort_svd = info->sort_svd;
        config->residual = outputs ? info->device_residual : 0;
        config->sweeps = outputs ? info->device_sweeps : 0;
    }
    return status;
}

static bool gesvdj_workspace_size(int64_t m, int64_t n, int64_t batch_size,
                                  cusolverEigMode_t jobz, size_t *per_matrix,
                                  size_t *total)
{
    if (m < 0 || n < 0 || batch_size < 1 ||
        (jobz != CUSOLVER_EIG_MODE_NOVECTOR &&
         jobz != CUSOLVER_EIG_MODE_VECTOR))
        return false;
    const uint64_t rows = (uint64_t)(m > n ? m : n);
    const uint64_t k = (uint64_t)(m < n ? m : n);
    if (!k) {
        *per_matrix = 0;
        *total = 0;
        return true;
    }
    if (rows > SIZE_MAX / (size_t)k)
        return false;
    size_t need = (size_t)rows * (size_t)k;
    if (jobz == CUSOLVER_EIG_MODE_VECTOR) {
        if ((size_t)k > SIZE_MAX / (size_t)k)
            return false;
        const size_t square = (size_t)k * (size_t)k;
        if (need > SIZE_MAX - square)
            return false;
        need += square;
    }
    if ((uint64_t)batch_size > SIZE_MAX / need)
        return false;
    *per_matrix = need;
    *total = need * (size_t)batch_size;
    return *total <= INT_MAX;
}

static bool gesvdj_packed_bytes(uint64_t leading_dimension,
                                uint64_t columns, uint64_t batch_size,
                                size_t width, size_t *bytes)
{
    if (!leading_dimension || !columns || !batch_size) {
        *bytes = 0;
        return true;
    }
    if (leading_dimension > SIZE_MAX / columns)
        return false;
    const size_t one_matrix = (size_t)leading_dimension * (size_t)columns;
    if ((size_t)batch_size > SIZE_MAX / one_matrix)
        return false;
    const size_t elements = one_matrix * (size_t)batch_size;
    if (elements > SIZE_MAX / width)
        return false;
    *bytes = elements * width;
    return true;
}

static cusolverStatus_t gesvdj_buffer_size(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int econ, int m, int n,
    int lda, int ldu, int ldv, gesvdjInfo_t params, int batch_size,
    int batched_api, int *lwork)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    if (!lwork || !valid_gesvdj_info(params) ||
        (jobz != CUSOLVER_EIG_MODE_NOVECTOR &&
         jobz != CUSOLVER_EIG_MODE_VECTOR) ||
        (!batched_api && econ != 0 && econ != 1) ||
        m < 0 || n < 0 || lda < (m ? m : 1) ||
        ldu < (m ? m : 1) || ldv < (n ? n : 1) ||
        batch_size < 1)
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (batched_api && (m > 32 || n > 32))
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    size_t per_matrix, total;
    if (!gesvdj_workspace_size(m, n, batch_size, jobz,
                               &per_matrix, &total))
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    (void)per_matrix;
    *lwork = total ? (int)total : 1;
    return CUSOLVER_STATUS_SUCCESS;
}

static cusolverStatus_t gesvdj_solve(
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int econ, int m, int n,
    void *a, int lda, void *s, void *u, int ldu, void *v, int ldv,
    void *work, int lwork, int *dev_info, gesvdjInfo_t params,
    int batch_size, size_t scalar_width_bytes, size_t real_width_bytes,
    enum solver_kernel compute_kernel, enum solver_kernel finish_kernel,
    int batched_api)
{
    cusolverStatus_t status = validate_handle(handle);
    if (status != CUSOLVER_STATUS_SUCCESS)
        return status;
    const bool vectors = jobz == CUSOLVER_EIG_MODE_VECTOR;
    if (jobz != CUSOLVER_EIG_MODE_NOVECTOR &&
        jobz != CUSOLVER_EIG_MODE_VECTOR)
        return invalid_argument(handle, dev_info, 1, a, s, work);
    if (!batched_api && econ != 0 && econ != 1)
        return invalid_argument(handle, dev_info, 2, a, s, work);
    if (m < 0)
        return invalid_argument(handle, dev_info, batched_api ? 2 : 3, a, s, work);
    if (n < 0)
        return invalid_argument(handle, dev_info, batched_api ? 3 : 4, a, s, work);
    if (lda < (m ? m : 1))
        return invalid_argument(handle, dev_info, batched_api ? 5 : 6, a, s, work);
    if (ldu < (m ? m : 1))
        return invalid_argument(handle, dev_info, batched_api ? 8 : 9, a, s, work);
    if (ldv < (n ? n : 1))
        return invalid_argument(handle, dev_info, batched_api ? 10 : 11, a, s, work);
    if (batch_size < 1)
        return invalid_argument(handle, dev_info, 15, a, s, work);
    if (batched_api && (m > 32 || n > 32))
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (!params || !valid_gesvdj_info(params))
        return invalid_argument(handle, dev_info, batched_api ? 14 : 15, a, s, work);

    size_t workspace_per_matrix, required_elements;
    if (!gesvdj_workspace_size(m, n, batch_size, jobz,
                               &workspace_per_matrix, &required_elements) ||
        required_elements > SIZE_MAX / scalar_width_bytes)
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    if (lwork < 0 || (size_t)lwork < (required_elements ? required_elements : 1))
        return invalid_argument(handle, dev_info, batched_api ? 12 : 13, a, s, work);

    const uint64_t k = (uint64_t)(m < n ? m : n);
    const uint64_t u_columns = econ ? k : (uint64_t)m;
    const uint64_t v_columns = econ ? k : (uint64_t)n;
    size_t a_bytes = 0, s_bytes = 0, u_bytes = 0, v_bytes = 0;
    if ((size_t)lwork > SIZE_MAX / scalar_width_bytes ||
        (m && n && !gesvdj_packed_bytes((uint64_t)lda, (uint64_t)n,
                             (uint64_t)batch_size, scalar_width_bytes, &a_bytes)) ||
        !gesvdj_packed_bytes(k, 1, (uint64_t)batch_size,
                             real_width_bytes, &s_bytes) ||
        (vectors && !gesvdj_packed_bytes((uint64_t)ldu, u_columns,
                                          (uint64_t)batch_size,
                                          scalar_width_bytes, &u_bytes)) ||
        (vectors && !gesvdj_packed_bytes((uint64_t)ldv, v_columns,
                                          (uint64_t)batch_size,
                                          scalar_width_bytes, &v_bytes)))
        return CUSOLVER_STATUS_NOT_SUPPORTED;
    const size_t workspace_bytes = (size_t)lwork * scalar_width_bytes;
    const size_t info_bytes = (size_t)batch_size * sizeof(int);
    if (!device_span(dev_info, info_bytes, _Alignof(int)))
        return CUSOLVER_STATUS_INVALID_VALUE;
    if (a_bytes && !device_span(a, a_bytes, scalar_width_bytes))
        return invalid_argument(handle, dev_info, batched_api ? 4 : 5, a, s, work);
    if (s_bytes && !device_span(s, s_bytes, real_width_bytes))
        return invalid_argument(handle, dev_info, batched_api ? 6 : 7, a, s, work);
    if (vectors && u_bytes && !device_span(u, u_bytes, scalar_width_bytes))
        return invalid_argument(handle, dev_info, batched_api ? 7 : 8, a, s, work);
    if (vectors && v_bytes && !device_span(v, v_bytes, scalar_width_bytes))
        return invalid_argument(handle, dev_info, batched_api ? 9 : 10, a, s, work);
    if (workspace_bytes && !device_span(work, workspace_bytes, scalar_width_bytes))
        return invalid_argument(handle, dev_info, batched_api ? 11 : 12, a, s, work);
    if ((overlaps(a, a_bytes, s, s_bytes) ||
         overlaps(a, a_bytes, work, workspace_bytes) ||
         overlaps(s, s_bytes, work, workspace_bytes) ||
         (vectors && (overlaps(a, a_bytes, u, u_bytes) ||
                      overlaps(a, a_bytes, v, v_bytes) ||
                      overlaps(s, s_bytes, u, u_bytes) ||
                      overlaps(s, s_bytes, v, v_bytes) ||
                      overlaps(u, u_bytes, v, v_bytes) ||
                      overlaps(u, u_bytes, work, workspace_bytes) ||
                      overlaps(v, v_bytes, work, workspace_bytes))) ||
         overlaps(dev_info, info_bytes, a, a_bytes) ||
         overlaps(dev_info, info_bytes, s, s_bytes) ||
         overlaps(dev_info, info_bytes, work, workspace_bytes) ||
         (vectors && (overlaps(dev_info, info_bytes, u, u_bytes) ||
                      overlaps(dev_info, info_bytes, v, v_bytes)))))
        return CUSOLVER_STATUS_INVALID_VALUE;

    struct gesvdj_config config;
    pthread_mutex_lock(&gesvdj_infos_lock);
    status = gesvdj_snapshot_locked(handle, params, !batched_api, &config);
    if (status != CUSOLVER_STATUS_SUCCESS)
    {
        pthread_mutex_unlock(&gesvdj_infos_lock);
        return status;
    }
    params->last_was_batched = batched_api;
    if (!config.tolerance_set)
        config.tolerance = real_width_bytes == sizeof(float) ?
            1.1920928955078125e-7 : 2.2204460492503131e-16;

    nvk_cusolver_gesvdj_params launch_params = {
        .a = (uintptr_t)a,
        .s = (uintptr_t)s,
        .u = vectors ? (uintptr_t)u : 0,
        .v = vectors ? (uintptr_t)v : 0,
        .work = (uintptr_t)work,
        .info = (uintptr_t)dev_info,
        .residual = config.residual,
        .sweeps = config.sweeps,
        .m = (uint64_t)m,
        .n = (uint64_t)n,
        .lda = (uint64_t)lda,
        .ldu = (uint64_t)ldu,
        .ldv = (uint64_t)ldv,
        .batch_size = (uint64_t)batch_size,
        .workspace_per_matrix = workspace_per_matrix,
        .tolerance = config.tolerance,
        .max_sweeps = (uint32_t)config.max_sweeps,
        .vector_mode = vectors,
        .econ = econ != 0,
        .sort_values = config.sort_svd,
        .batched = batched_api
    };
    status = launch(handle, GESVDJ_IMAGE, compute_kernel,
                    (unsigned int)batch_size, &launch_params);
    if (status == CUSOLVER_STATUS_SUCCESS && vectors)
        status = launch(handle, GESVDJ_IMAGE, finish_kernel,
                        (unsigned int)batch_size, &launch_params);
    pthread_mutex_unlock(&gesvdj_infos_lock);
    return status;
}

#define DEFINE_GESVDJ(prefix, scalar, real_scalar, width, real_width, compute_kernel, finish_kernel) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##_bufferSize( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int econ, int m, int n, \
    const scalar *a, int lda, const real_scalar *s, const scalar *u, int ldu, \
    const scalar *v, int ldv, int *lwork, gesvdjInfo_t params) \
{ \
    CUSOLVER_API_GUARD; \
    (void)a; (void)s; (void)u; (void)v; \
    return gesvdj_buffer_size(handle, jobz, econ, m, n, lda, ldu, ldv, \
                              params, 1, 0, lwork); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int econ, int m, int n, \
    scalar *a, int lda, real_scalar *s, scalar *u, int ldu, scalar *v, int ldv, \
    scalar *work, int lwork, int *info, gesvdjInfo_t params) \
{ \
    CUSOLVER_API_GUARD; \
    return gesvdj_solve(handle, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, \
                        work, lwork, info, params, 1, width, real_width, \
                        compute_kernel, finish_kernel, 0); \
}

DEFINE_GESVDJ(Sgesvdj, float, float, sizeof(float), sizeof(float), GESVDJ_S32_COMPUTE, GESVDJ_S32_FINISH)
DEFINE_GESVDJ(Dgesvdj, double, double, sizeof(double), sizeof(double), GESVDJ_S64_COMPUTE, GESVDJ_S64_FINISH)
DEFINE_GESVDJ(Cgesvdj, cuComplex, float, sizeof(cuComplex), sizeof(float), GESVDJ_C32_COMPUTE, GESVDJ_C32_FINISH)
DEFINE_GESVDJ(Zgesvdj, cuDoubleComplex, double, sizeof(cuDoubleComplex), sizeof(double), GESVDJ_C64_COMPUTE, GESVDJ_C64_FINISH)
#undef DEFINE_GESVDJ

#define DEFINE_GESVDJ_BATCHED(prefix, scalar, real_scalar, width, real_width, compute_kernel, finish_kernel) \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix##_bufferSize( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int m, int n, \
    const scalar *a, int lda, const real_scalar *s, const scalar *u, int ldu, \
    const scalar *v, int ldv, int *lwork, gesvdjInfo_t params, int batchSize) \
{ \
    CUSOLVER_API_GUARD; \
    (void)a; (void)s; (void)u; (void)v; \
    return gesvdj_buffer_size(handle, jobz, 0, m, n, lda, ldu, ldv, \
                              params, batchSize, 1, lwork); \
} \
cusolverStatus_t CUSOLVERAPI cusolverDn##prefix( \
    cusolverDnHandle_t handle, cusolverEigMode_t jobz, int m, int n, \
    scalar *a, int lda, real_scalar *s, scalar *u, int ldu, scalar *v, int ldv, \
    scalar *work, int lwork, int *info, gesvdjInfo_t params, int batchSize) \
{ \
    CUSOLVER_API_GUARD; \
    return gesvdj_solve(handle, jobz, 0, m, n, a, lda, s, u, ldu, v, ldv, \
                        work, lwork, info, params, batchSize, width, real_width, \
                        compute_kernel, finish_kernel, 1); \
}

DEFINE_GESVDJ_BATCHED(SgesvdjBatched, float, float, sizeof(float), sizeof(float), GESVDJ_S32_COMPUTE, GESVDJ_S32_FINISH)
DEFINE_GESVDJ_BATCHED(DgesvdjBatched, double, double, sizeof(double), sizeof(double), GESVDJ_S64_COMPUTE, GESVDJ_S64_FINISH)
DEFINE_GESVDJ_BATCHED(CgesvdjBatched, cuComplex, float, sizeof(cuComplex), sizeof(float), GESVDJ_C32_COMPUTE, GESVDJ_C32_FINISH)
DEFINE_GESVDJ_BATCHED(ZgesvdjBatched, cuDoubleComplex, double, sizeof(cuDoubleComplex), sizeof(double), GESVDJ_C64_COMPUTE, GESVDJ_C64_FINISH)
#undef DEFINE_GESVDJ_BATCHED
