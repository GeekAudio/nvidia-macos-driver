#include <cuda_runtime_api.h>
#include <cusolverDn.h>

#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK_CUDA(call) do { \
    cuda_status = (call); \
    if (cuda_status != cudaSuccess) { \
        fprintf(stderr, "FAIL %s:%d %s -> CUDA %d\n", \
                __FILE__, __LINE__, #call, (int)cuda_status); \
        goto cleanup; \
    } \
} while (0)

#define CHECK_SOLVER(call) do { \
    solver_status = (call); \
    if (solver_status != CUSOLVER_STATUS_SUCCESS) { \
        fprintf(stderr, "FAIL %s:%d %s -> cuSOLVER %d\n", \
                __FILE__, __LINE__, #call, (int)solver_status); \
        goto cleanup; \
    } \
} while (0)

enum { TYPE_S, TYPE_D, TYPE_C, TYPE_Z };

static size_t scalar_bytes(int type)
{
    return type == TYPE_S ? sizeof(float) :
           type == TYPE_D ? sizeof(double) :
           type == TYPE_C ? sizeof(cuComplex) : sizeof(cuDoubleComplex);
}

static size_t real_bytes(int type)
{
    return (type & 1) ? sizeof(double) : sizeof(float);
}

static double complex load_value(const void *data, int type, size_t index)
{
    switch (type) {
    case TYPE_S: return ((const float *)data)[index];
    case TYPE_D: return ((const double *)data)[index];
    case TYPE_C: {
        const cuComplex value = ((const cuComplex *)data)[index];
        return (double)value.x + I * (double)value.y;
    }
    default: {
        const cuDoubleComplex value = ((const cuDoubleComplex *)data)[index];
        return value.x + I * value.y;
    }
    }
}

static void store_value(void *data, int type, size_t index, double complex value)
{
    switch (type) {
    case TYPE_S: ((float *)data)[index] = (float)creal(value); break;
    case TYPE_D: ((double *)data)[index] = creal(value); break;
    case TYPE_C:
        ((cuComplex *)data)[index] = (cuComplex){
            (float)creal(value), (float)cimag(value)};
        break;
    default:
        ((cuDoubleComplex *)data)[index] = (cuDoubleComplex){
            creal(value), cimag(value)};
        break;
    }
}

static double load_real(const void *data, int type, size_t index)
{
    return (type & 1) ? ((const double *)data)[index] :
                        ((const float *)data)[index];
}

static int is_sentinel(const void *data, int type, size_t index)
{
    const double complex expected = type < TYPE_C ? 1105.25 :
                                                       1105.25 - 905.5 * I;
    return cabs(load_value(data, type, index) - expected) == 0.0;
}

#define DEFINE_TYPED_CALLS(tag, scalar, real_scalar) \
static cusolverStatus_t query_##tag(cusolverDnHandle_t handle, \
    cusolverEigMode_t jobz, int econ, int m, int n, const void *a, int lda, \
    const void *s, const void *u, int ldu, const void *v, int ldv, int *lwork, \
    gesvdjInfo_t params) \
{ \
    return cusolverDn##tag##gesvdj_bufferSize(handle, jobz, econ, m, n, \
        (const scalar *)a, lda, (const real_scalar *)s, (const scalar *)u, ldu, \
        (const scalar *)v, ldv, lwork, params); \
} \
static cusolverStatus_t solve_##tag(cusolverDnHandle_t handle, \
    cusolverEigMode_t jobz, int econ, int m, int n, void *a, int lda, void *s, \
    void *u, int ldu, void *v, int ldv, void *work, int lwork, int *info, \
    gesvdjInfo_t params) \
{ \
    return cusolverDn##tag##gesvdj(handle, jobz, econ, m, n, (scalar *)a, lda, \
        (real_scalar *)s, (scalar *)u, ldu, (scalar *)v, ldv, (scalar *)work, \
        lwork, info, params); \
} \
static cusolverStatus_t query_##tag##_batch(cusolverDnHandle_t handle, \
    cusolverEigMode_t jobz, int m, int n, const void *a, int lda, const void *s, \
    const void *u, int ldu, const void *v, int ldv, int *lwork, \
    gesvdjInfo_t params, int batch) \
{ \
    return cusolverDn##tag##gesvdjBatched_bufferSize(handle, jobz, m, n, \
        (const scalar *)a, lda, (const real_scalar *)s, (const scalar *)u, ldu, \
        (const scalar *)v, ldv, lwork, params, batch); \
} \
static cusolverStatus_t solve_##tag##_batch(cusolverDnHandle_t handle, \
    cusolverEigMode_t jobz, int m, int n, void *a, int lda, void *s, void *u, \
    int ldu, void *v, int ldv, void *work, int lwork, int *info, \
    gesvdjInfo_t params, int batch) \
{ \
    return cusolverDn##tag##gesvdjBatched(handle, jobz, m, n, (scalar *)a, lda, \
        (real_scalar *)s, (scalar *)u, ldu, (scalar *)v, ldv, (scalar *)work, \
        lwork, info, params, batch); \
}

DEFINE_TYPED_CALLS(S, float, float)
DEFINE_TYPED_CALLS(D, double, double)
DEFINE_TYPED_CALLS(C, cuComplex, float)
DEFINE_TYPED_CALLS(Z, cuDoubleComplex, double)

static cusolverStatus_t query(int type, cusolverDnHandle_t handle,
    cusolverEigMode_t jobz, int econ, int m, int n, const void *a, int lda,
    const void *s, const void *u, int ldu, const void *v, int ldv, int *lwork,
    gesvdjInfo_t params)
{
    switch (type) {
    case TYPE_S: return query_S(handle, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, lwork, params);
    case TYPE_D: return query_D(handle, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, lwork, params);
    case TYPE_C: return query_C(handle, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, lwork, params);
    default: return query_Z(handle, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, lwork, params);
    }
}

static cusolverStatus_t solve(int type, cusolverDnHandle_t handle,
    cusolverEigMode_t jobz, int econ, int m, int n, void *a, int lda, void *s,
    void *u, int ldu, void *v, int ldv, void *work, int lwork, int *info,
    gesvdjInfo_t params)
{
    switch (type) {
    case TYPE_S: return solve_S(handle, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, work, lwork, info, params);
    case TYPE_D: return solve_D(handle, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, work, lwork, info, params);
    case TYPE_C: return solve_C(handle, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, work, lwork, info, params);
    default: return solve_Z(handle, jobz, econ, m, n, a, lda, s, u, ldu, v, ldv, work, lwork, info, params);
    }
}

static cusolverStatus_t query_batch(int type, cusolverDnHandle_t handle,
    cusolverEigMode_t jobz, int m, int n, const void *a, int lda,
    const void *s, const void *u, int ldu, const void *v, int ldv, int *lwork,
    gesvdjInfo_t params, int batch)
{
    switch (type) {
    case TYPE_S: return query_S_batch(handle, jobz, m, n, a, lda, s, u, ldu, v, ldv, lwork, params, batch);
    case TYPE_D: return query_D_batch(handle, jobz, m, n, a, lda, s, u, ldu, v, ldv, lwork, params, batch);
    case TYPE_C: return query_C_batch(handle, jobz, m, n, a, lda, s, u, ldu, v, ldv, lwork, params, batch);
    default: return query_Z_batch(handle, jobz, m, n, a, lda, s, u, ldu, v, ldv, lwork, params, batch);
    }
}

static cusolverStatus_t solve_batch(int type, cusolverDnHandle_t handle,
    cusolverEigMode_t jobz, int m, int n, void *a, int lda, void *s, void *u,
    int ldu, void *v, int ldv, void *work, int lwork, int *info,
    gesvdjInfo_t params, int batch)
{
    switch (type) {
    case TYPE_S: return solve_S_batch(handle, jobz, m, n, a, lda, s, u, ldu, v, ldv, work, lwork, info, params, batch);
    case TYPE_D: return solve_D_batch(handle, jobz, m, n, a, lda, s, u, ldu, v, ldv, work, lwork, info, params, batch);
    case TYPE_C: return solve_C_batch(handle, jobz, m, n, a, lda, s, u, ldu, v, ldv, work, lwork, info, params, batch);
    default: return solve_Z_batch(handle, jobz, m, n, a, lda, s, u, ldu, v, ldv, work, lwork, info, params, batch);
    }
}

static double complex input_value(int type, int row, int column)
{
    static const double complex values[6] = {
        1.0 + 0.5 * I, 2.0 - 1.0 * I,
        3.0 + 0.0 * I, -1.0 + 2.0 * I,
        0.5 - 1.0 * I, 4.0 + 0.25 * I
    };
    double complex value = values[row * 2 + column];
    if (type < TYPE_C)
        value = creal(value);
    return value;
}

static int check_factor(const void *factor, int type, int rows, int columns,
                        int ld, double tolerance, const char *name)
{
    for (int i = 0; i < columns; ++i) {
        for (int j = 0; j < columns; ++j) {
            double complex dot = 0.0;
            for (int row = 0; row < rows; ++row)
                dot += conj(load_value(factor, type, (size_t)row + (size_t)i * ld)) *
                       load_value(factor, type, (size_t)row + (size_t)j * ld);
            const double expected = i == j ? 1.0 : 0.0;
            if (cabs(dot - expected) > tolerance) {
                fprintf(stderr, "FAIL %s orthogonality (%d,%d) error=%.3e\n",
                        name, i, j, cabs(dot - expected));
                return 0;
            }
        }
    }
    return 1;
}

static int check_single(cusolverDnHandle_t handle, int type, int econ,
                        cusolverEigMode_t jobz)
{
    const int m = 3, n = 2, k = 2;
    const int lda = 4, ldu = 4, ldv = 3;
    const int u_columns = econ ? k : m;
    const int v_columns = econ ? k : n;
    const int vectors = jobz == CUSOLVER_EIG_MODE_VECTOR;
    const size_t width = scalar_bytes(type), swidth = real_bytes(type);
    const size_t a_count = (size_t)lda * n;
    const size_t u_count = (size_t)ldu * u_columns;
    const size_t v_count = (size_t)ldv * v_columns;
    const double tolerance = (type & 1) ? 2e-13 : 2e-6;
    const double factor_tolerance = (type & 1) ? 2e-11 : 2e-4;
    void *host_a = calloc(a_count, width);
    void *host_s = calloc(k, swidth);
    void *host_u = vectors ? malloc(u_count * width) : NULL;
    void *host_v = vectors ? malloc(v_count * width) : NULL;
    void *device_a = NULL, *device_s = NULL, *device_u = NULL, *device_v = NULL;
    void *device_work = NULL;
    int *device_info = NULL;
    gesvdjInfo_t params = NULL;
    int lwork = -1, info = -1, passed = 0;
    double residual = 0.0;
    int sweeps = 0;
    double norm_a2 = 0.0;
    cudaError_t cuda_status = cudaSuccess;
    cusolverStatus_t solver_status = CUSOLVER_STATUS_SUCCESS;
    const char *prefix = type == TYPE_S ? "S" : type == TYPE_D ? "D" :
                         type == TYPE_C ? "C" : "Z";
    char label[64];
    (void)snprintf(label, sizeof(label), "%s gesvdj econ=%d vectors=%d",
                   prefix, econ, vectors);
    if (!host_a || !host_s || (vectors && (!host_u || !host_v)))
        goto cleanup;
    for (size_t index = 0; index < a_count; ++index)
        store_value(host_a, type, index, 1105.25 - 905.5 * I);
    for (int column = 0; column < n; ++column)
        for (int row = 0; row < m; ++row) {
            store_value(host_a, type, (size_t)row + (size_t)column * lda,
                        input_value(type, row, column));
            norm_a2 += pow(cabs(input_value(type, row, column)), 2.0);
        }
    if (vectors) {
        for (size_t index = 0; index < u_count; ++index)
            store_value(host_u, type, index, 1105.25 - 905.5 * I);
        for (size_t index = 0; index < v_count; ++index)
            store_value(host_v, type, index, 1105.25 - 905.5 * I);
    }

    CHECK_SOLVER(cusolverDnCreateGesvdjInfo(&params));
    CHECK_SOLVER(cusolverDnXgesvdjSetTolerance(params, tolerance));
    CHECK_SOLVER(cusolverDnXgesvdjSetMaxSweeps(params, 100));
    CHECK_SOLVER(cusolverDnXgesvdjSetSortEig(params, 1));
    CHECK_CUDA(cudaMalloc(&device_a, a_count * width));
    CHECK_CUDA(cudaMalloc(&device_s, k * swidth));
    if (vectors) {
        CHECK_CUDA(cudaMalloc(&device_u, u_count * width));
        CHECK_CUDA(cudaMalloc(&device_v, v_count * width));
    }
    CHECK_CUDA(cudaMalloc((void **)&device_info, sizeof(*device_info)));
    CHECK_CUDA(cudaMemcpy(device_a, host_a, a_count * width, cudaMemcpyHostToDevice));
    if (vectors) {
        CHECK_CUDA(cudaMemcpy(device_u, host_u, u_count * width, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(device_v, host_v, v_count * width, cudaMemcpyHostToDevice));
    }
    CHECK_SOLVER(query(type, handle, jobz, econ, m, n, device_a, lda, device_s,
                       device_u, ldu, device_v, ldv, &lwork, params));
    const int expected_lwork = (m > n ? m : n) * k +
                               (vectors ? k * k : 0);
    if (lwork != expected_lwork) {
        fprintf(stderr, "FAIL %s lwork=%d expected=%d\n", label, lwork,
                expected_lwork);
        goto cleanup;
    }
    CHECK_CUDA(cudaMalloc(&device_work, (size_t)lwork * width));
    CHECK_SOLVER(solve(type, handle, jobz, econ, m, n, device_a, lda, device_s,
                       device_u, ldu, device_v, ldv, device_work, lwork,
                       device_info, params));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(host_s, device_s, k * swidth, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    if (info != 0 || !isfinite(load_real(host_s, type, 0)) ||
        !isfinite(load_real(host_s, type, 1)) ||
        load_real(host_s, type, 0) < load_real(host_s, type, 1)) {
        fprintf(stderr, "FAIL %s info=%d singular values %.8g %.8g\n", label,
                info, load_real(host_s, type, 0), load_real(host_s, type, 1));
        goto cleanup;
    }
    CHECK_SOLVER(cusolverDnXgesvdjGetResidual(handle, params, &residual));
    CHECK_SOLVER(cusolverDnXgesvdjGetSweeps(handle, params, &sweeps));
    if (!isfinite(residual) || residual < 0.0 ||
        residual > tolerance * sqrt(norm_a2) * (1.0 + 1e-8) ||
        sweeps < 1 || sweeps > 100) {
        fprintf(stderr, "FAIL %s residual=%.4e sweeps=%d\n", label, residual,
                sweeps);
        goto cleanup;
    }
    if (vectors) {
        double norm_a2 = 0.0, reconstruction2 = 0.0;
        CHECK_CUDA(cudaMemcpy(host_u, device_u, u_count * width, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(host_v, device_v, v_count * width, cudaMemcpyDeviceToHost));
        for (int column = 0; column < n; ++column) {
            for (int row = 0; row < m; ++row) {
                double complex reconstructed = 0.0;
                for (int q = 0; q < k; ++q)
                    reconstructed += load_value(host_u, type, (size_t)row + (size_t)q * ldu) *
                        load_real(host_s, type, (size_t)q) *
                        conj(load_value(host_v, type, (size_t)column + (size_t)q * ldv));
                const double complex source = input_value(type, row, column);
                reconstruction2 += pow(cabs(source - reconstructed), 2.0);
                norm_a2 += pow(cabs(source), 2.0);
            }
        }
        if (sqrt(reconstruction2 / norm_a2) > factor_tolerance ||
            !check_factor(host_u, type, m, u_columns, ldu, factor_tolerance, "U") ||
            !check_factor(host_v, type, n, v_columns, ldv, factor_tolerance, "V")) {
            fprintf(stderr, "FAIL %s reconstruction rel=%.3e\n", label,
                    sqrt(reconstruction2 / norm_a2));
            goto cleanup;
        }
        for (int column = 0; column < u_columns; ++column)
            for (int row = m; row < ldu; ++row)
                if (!is_sentinel(host_u, type,
                                 (size_t)row + (size_t)column * ldu)) {
                    fprintf(stderr, "FAIL %s U padding modified\n", label);
                    goto cleanup;
                }
        for (int column = 0; column < v_columns; ++column)
            for (int row = n; row < ldv; ++row)
                if (!is_sentinel(host_v, type,
                                 (size_t)row + (size_t)column * ldv)) {
                    fprintf(stderr, "FAIL %s V padding modified\n", label);
                    goto cleanup;
                }
    }
    printf("PASS %s residual=%.3e sweeps=%d\n", label, residual, sweeps);
    passed = 1;

cleanup:
    if (params) (void)cusolverDnDestroyGesvdjInfo(params);
    if (device_info) (void)cudaFree(device_info);
    if (device_work) (void)cudaFree(device_work);
    if (device_v) (void)cudaFree(device_v);
    if (device_u) (void)cudaFree(device_u);
    if (device_s) (void)cudaFree(device_s);
    if (device_a) (void)cudaFree(device_a);
    free(host_v);
    free(host_u);
    free(host_s);
    free(host_a);
    return passed;
}

static int check_batch(cusolverDnHandle_t handle, int type)
{
    const int m = 2, n = 2, batch = 3;
    const int lda = 3, ldu = 3, ldv = 3;
    const size_t width = scalar_bytes(type), swidth = real_bytes(type);
    const size_t matrix_count = (size_t)lda * n * batch;
    const size_t u_count = (size_t)ldu * m * batch;
    const size_t v_count = (size_t)ldv * n * batch;
    const double tolerance = (type & 1) ? 2e-13 : 2e-6;
    void *host_a = calloc(matrix_count, width);
    void *host_s = calloc((size_t)n * batch, swidth);
    void *host_u = malloc(u_count * width);
    void *host_v = malloc(v_count * width);
    void *device_a = NULL, *device_s = NULL, *device_u = NULL, *device_v = NULL;
    void *device_work = NULL;
    int *device_info = NULL;
    int host_info[3] = {-1, -1, -1};
    gesvdjInfo_t params = NULL;
    int lwork = -1, passed = 0;
    double residual = 0.0;
    cudaError_t cuda_status = cudaSuccess;
    cusolverStatus_t solver_status = CUSOLVER_STATUS_SUCCESS;
    const char *prefix = type == TYPE_S ? "S" : type == TYPE_D ? "D" :
                         type == TYPE_C ? "C" : "Z";
    char label[64];
    (void)snprintf(label, sizeof(label), "%s gesvdjBatched", prefix);
    if (!host_a || !host_s || !host_u || !host_v)
        goto cleanup;
    for (size_t index = 0; index < matrix_count; ++index)
        store_value(host_a, type, index, 1105.25 - 905.5 * I);
    for (size_t index = 0; index < u_count; ++index)
        store_value(host_u, type, index, 1105.25 - 905.5 * I);
    for (size_t index = 0; index < v_count; ++index)
        store_value(host_v, type, index, 1105.25 - 905.5 * I);
    for (int b = 0; b < batch; ++b) {
        store_value(host_a, type, (size_t)b * lda * n + 0, b == 0 ? 1.0 : b == 1 ? 4.0 : 1.0);
        store_value(host_a, type, (size_t)b * lda * n + 1, b == 2 ? 2.0 : 0.0);
        store_value(host_a, type, (size_t)b * lda * n + (size_t)lda, b == 2 ? 2.0 : 0.0);
        store_value(host_a, type, (size_t)b * lda * n + (size_t)lda + 1, b == 0 ? 3.0 : b == 1 ? 1.0 : 4.0);
    }
    CHECK_SOLVER(cusolverDnCreateGesvdjInfo(&params));
    CHECK_SOLVER(cusolverDnXgesvdjSetTolerance(params, tolerance));
    CHECK_SOLVER(cusolverDnXgesvdjSetMaxSweeps(params, 100));
    CHECK_SOLVER(cusolverDnXgesvdjSetSortEig(params, 0));
    CHECK_CUDA(cudaMalloc(&device_a, matrix_count * width));
    CHECK_CUDA(cudaMalloc(&device_s, (size_t)n * batch * swidth));
    CHECK_CUDA(cudaMalloc(&device_u, u_count * width));
    CHECK_CUDA(cudaMalloc(&device_v, v_count * width));
    CHECK_CUDA(cudaMalloc((void **)&device_info, sizeof(host_info)));
    CHECK_CUDA(cudaMemcpy(device_a, host_a, matrix_count * width, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_u, host_u, u_count * width, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_v, host_v, v_count * width, cudaMemcpyHostToDevice));
    CHECK_SOLVER(query_batch(type, handle, CUSOLVER_EIG_MODE_VECTOR, m, n,
        device_a, lda, device_s, device_u, ldu, device_v, ldv, &lwork, params, batch));
    const int expected_lwork = batch * (m * n + n * n);
    if (lwork != expected_lwork) {
        fprintf(stderr, "FAIL %s lwork=%d expected=%d\n", label, lwork,
                expected_lwork);
        goto cleanup;
    }
    CHECK_CUDA(cudaMalloc(&device_work, (size_t)lwork * width));
    CHECK_SOLVER(solve_batch(type, handle, CUSOLVER_EIG_MODE_VECTOR, m, n,
        device_a, lda, device_s, device_u, ldu, device_v, ldv, device_work,
        lwork, device_info, params, batch));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(host_s, device_s, (size_t)n * batch * swidth,
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(host_info, device_info, sizeof(host_info), cudaMemcpyDeviceToHost));
    for (int b = 0; b < batch; ++b) {
        if (host_info[b] != 0) {
            fprintf(stderr, "FAIL %s info[%d]=%d\n", label, b, host_info[b]);
            goto cleanup;
        }
        if (b < 2) {
            const double first = load_real(host_s, type, (size_t)b * n);
            const double second = load_real(host_s, type, (size_t)b * n + 1);
            const double expected_first = b == 0 ? 1.0 : 4.0;
            const double expected_second = b == 0 ? 3.0 : 1.0;
            if (fabs(first - expected_first) > tolerance * 10 ||
                fabs(second - expected_second) > tolerance * 10) {
                fprintf(stderr, "FAIL %s batch[%d] unsorted sigma %.8g %.8g\n",
                        label, b, first, second);
                goto cleanup;
            }
        }
    }
    if (cusolverDnXgesvdjGetResidual(handle, params, &residual) !=
            CUSOLVER_STATUS_NOT_SUPPORTED ||
        cusolverDnXgesvdjGetSweeps(handle, params, (int *)&host_info[0]) !=
            CUSOLVER_STATUS_NOT_SUPPORTED) {
        fprintf(stderr, "FAIL %s batched residual/sweeps getter should be unsupported\n",
                label);
        goto cleanup;
    }
    CHECK_CUDA(cudaMemcpy(host_u, device_u, u_count * width, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(host_v, device_v, v_count * width, cudaMemcpyDeviceToHost));
    for (int b = 0; b < batch; ++b) {
        const size_t a0 = (size_t)b * lda * n;
        const size_t u0 = (size_t)b * ldu * m;
        const size_t v0 = (size_t)b * ldv * n;
        for (int column = 0; column < n; ++column) {
            for (int row = 0; row < m; ++row) {
                double complex reconstructed = 0.0;
                for (int q = 0; q < n; ++q)
                    reconstructed += load_value(host_u, type, u0 + (size_t)row + (size_t)q * ldu) *
                        load_real(host_s, type, (size_t)b * n + q) *
                        conj(load_value(host_v, type, v0 + (size_t)column + (size_t)q * ldv));
                const double complex source = load_value(host_a, type,
                    a0 + (size_t)row + (size_t)column * lda);
                const double scale = fmax(1.0, cabs(source));
                if (cabs(source - reconstructed) > tolerance * 100 * scale) {
                    fprintf(stderr, "FAIL %s reconstruction batch=%d\n", label, b);
                    goto cleanup;
                }
            }
        }
        for (int column = 0; column < m; ++column)
            for (int row = m; row < ldu; ++row)
                if (!is_sentinel(host_u, type,
                                 u0 + (size_t)row + (size_t)column * ldu)) {
                    fprintf(stderr, "FAIL %s U padding modified batch=%d\n", label, b);
                    goto cleanup;
                }
        for (int column = 0; column < n; ++column)
            for (int row = n; row < ldv; ++row)
                if (!is_sentinel(host_v, type,
                                 v0 + (size_t)row + (size_t)column * ldv)) {
                    fprintf(stderr, "FAIL %s V padding modified batch=%d\n", label, b);
                    goto cleanup;
                }
        if (!check_factor((char *)host_u + u0 * width, type, m, m, ldu,
                          (type & 1) ? 2e-11 : 2e-4, "batched U") ||
            !check_factor((char *)host_v + v0 * width, type, n, n, ldv,
                          (type & 1) ? 2e-11 : 2e-4, "batched V"))
            goto cleanup;
    }
    printf("PASS %s batch=%d sortSvd=0\n", label, batch);
    passed = 1;

cleanup:
    if (params) (void)cusolverDnDestroyGesvdjInfo(params);
    if (device_info) (void)cudaFree(device_info);
    if (device_work) (void)cudaFree(device_work);
    if (device_v) (void)cudaFree(device_v);
    if (device_u) (void)cudaFree(device_u);
    if (device_s) (void)cudaFree(device_s);
    if (device_a) (void)cudaFree(device_a);
    free(host_v);
    free(host_u);
    free(host_s);
    free(host_a);
    return passed;
}

int main(void)
{
    cusolverDnHandle_t handle = NULL;
    cusolverStatus_t solver_status = cusolverDnCreate(&handle);
    if (solver_status != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL cusolverDnCreate -> %d\n", (int)solver_status);
        return 1;
    }
    for (int type = TYPE_S; type <= TYPE_Z; ++type) {
        if (!check_single(handle, type, 0, CUSOLVER_EIG_MODE_VECTOR) ||
            !check_single(handle, type, 1, CUSOLVER_EIG_MODE_VECTOR) ||
            !check_single(handle, type, 1, CUSOLVER_EIG_MODE_NOVECTOR) ||
            !check_batch(handle, type)) {
            (void)cusolverDnDestroy(handle);
            return 1;
        }
    }
    solver_status = cusolverDnDestroy(handle);
    if (solver_status != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL cusolverDnDestroy -> %d\n", (int)solver_status);
        return 1;
    }
    puts("S/D/C/Z gesvdj and gesvdjBatched GPU fixture passed");
    return 0;
}
