#include <cusolverDn.h>
#include <cuda_runtime_api.h>

#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CALL(call)                                                       \
    do {                                                                      \
        cudaError_t status_ = (call);                                         \
        if (status_ != cudaSuccess) {                                         \
            fprintf(stderr, "FAIL %s:%d %s -> CUDA %d (%s)\n",              \
                    __FILE__, __LINE__, #call, (int)status_,                 \
                    cudaGetErrorString(status_));                            \
            goto cleanup;                                                     \
        }                                                                     \
    } while (0)

#define SOLVER_CALL(call)                                                     \
    do {                                                                      \
        cusolverStatus_t status_ = (call);                                    \
        if (status_ != CUSOLVER_STATUS_SUCCESS) {                             \
            fprintf(stderr, "FAIL %s:%d %s -> cuSOLVER %d\n",               \
                    __FILE__, __LINE__, #call, (int)status_);                 \
            goto cleanup;                                                     \
        }                                                                     \
    } while (0)

enum gesvda_type { GESVDA_S, GESVDA_D, GESVDA_C, GESVDA_Z };

static size_t scalar_width(enum gesvda_type type)
{
    switch (type) {
    case GESVDA_S: return sizeof(float);
    case GESVDA_D: return sizeof(double);
    case GESVDA_C: return sizeof(cuComplex);
    case GESVDA_Z: return sizeof(cuDoubleComplex);
    }
    return 0;
}

static size_t real_width(enum gesvda_type type)
{
    return type == GESVDA_D || type == GESVDA_Z ? sizeof(double) : sizeof(float);
}

static int is_complex(enum gesvda_type type)
{
    return type == GESVDA_C || type == GESVDA_Z;
}

static int is_fp64(enum gesvda_type type)
{
    return type == GESVDA_D || type == GESVDA_Z;
}

static void store_scalar(void *data, enum gesvda_type type, size_t index,
                         double complex value)
{
    if (type == GESVDA_S)
        ((float *)data)[index] = (float)creal(value);
    else if (type == GESVDA_D)
        ((double *)data)[index] = creal(value);
    else if (type == GESVDA_C)
        ((cuComplex *)data)[index] = (cuComplex){(float)creal(value),
                                                (float)cimag(value)};
    else
        ((cuDoubleComplex *)data)[index] = (cuDoubleComplex){creal(value),
                                                            cimag(value)};
}

static double complex load_scalar(const void *data, enum gesvda_type type,
                                  size_t index)
{
    if (type == GESVDA_S)
        return ((const float *)data)[index];
    if (type == GESVDA_D)
        return ((const double *)data)[index];
    if (type == GESVDA_C) {
        const cuComplex value = ((const cuComplex *)data)[index];
        return (double)value.x + I * (double)value.y;
    }
    const cuDoubleComplex value = ((const cuDoubleComplex *)data)[index];
    return value.x + I * value.y;
}

static double load_real(const void *data, enum gesvda_type type, size_t index)
{
    return is_fp64(type) ? ((const double *)data)[index]
                         : ((const float *)data)[index];
}

static void store_real(void *data, enum gesvda_type type, size_t index,
                       double value)
{
    if (is_fp64(type))
        ((double *)data)[index] = value;
    else
        ((float *)data)[index] = (float)value;
}

static void fill_known_matrix(void *data, enum gesvda_type type, int lda,
                              long long stride_a, int batch)
{
    const int m = 5, n = 3;
    double complex q[15] = {0}, v[9] = {0};
    const double half = 1.0 / sqrt(2.0);
    const int complex_values = is_complex(type);
    q[0 * n + 0] = 1.0;
    q[1 * n + 1] = half;
    q[2 * n + 1] = complex_values ? I * half : half;
    q[3 * n + 2] = 0.8;
    q[4 * n + 2] = 0.6;
    const double cosine = cos(0.37), sine = sin(0.37);
    const double complex phase = complex_values
        ? cos(0.51) + I * sin(0.51) : 1.0;
    v[0 * n + 0] = cosine;
    v[1 * n + 0] = sine * phase;
    v[0 * n + 1] = -sine * conj(phase);
    v[1 * n + 1] = cosine;
    v[2 * n + 2] = 1.0;
    const double singular_values[2][3] = {
        {5.0, 2.5, 0.9}, {4.25, 1.75, 0.65}
    };
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < lda; ++row)
            store_scalar(data, type, (size_t)batch * stride_a + row +
                         (size_t)column * lda, 1301.0 - I * 71.0);
        for (int row = 0; row < m; ++row) {
            double complex value = 0.0;
            for (int k = 0; k < n; ++k)
                value += q[row * n + k] * singular_values[batch][k] *
                         conj(v[column * n + k]);
            store_scalar(data, type, (size_t)batch * stride_a + row +
                         (size_t)column * lda, value);
        }
    }
}

static double complex expected_element(enum gesvda_type type, int row,
                                       int column, int rank, int batch)
{
    const int n = 3;
    double complex q[15] = {0}, v[9] = {0};
    const double half = 1.0 / sqrt(2.0);
    q[0 * n + 0] = 1.0;
    q[1 * n + 1] = half;
    q[2 * n + 1] = is_complex(type) ? I * half : half;
    q[3 * n + 2] = 0.8;
    q[4 * n + 2] = 0.6;
    const double cosine = cos(0.37), sine = sin(0.37);
    const double complex phase = is_complex(type)
        ? cos(0.51) + I * sin(0.51) : 1.0;
    v[0 * n + 0] = cosine;
    v[1 * n + 0] = sine * phase;
    v[0 * n + 1] = -sine * conj(phase);
    v[1 * n + 1] = cosine;
    v[2 * n + 2] = 1.0;
    const double singular_values[2][3] = {
        {5.0, 2.5, 0.9}, {4.25, 1.75, 0.65}
    };
    double complex result = 0.0;
    for (int k = 0; k < rank; ++k)
        result += q[row * n + k] * singular_values[batch][k] *
                  conj(v[column * n + k]);
    return result;
}

static cusolverStatus_t query(cusolverDnHandle_t handle, enum gesvda_type type,
                              cusolverEigMode_t jobz, int rank,
                              const void *a, int lda,
                              long long stride_a, const void *s,
                              long long stride_s, const void *u, int ldu,
                              long long stride_u, const void *v, int ldv,
                              long long stride_v, int *lwork, int batch_size)
{
    if (type == GESVDA_S)
        return cusolverDnSgesvdaStridedBatched_bufferSize(handle,
            jobz, rank, 5, 3, a, lda, stride_a, s,
            stride_s, u, ldu, stride_u, v, ldv, stride_v, lwork, batch_size);
    if (type == GESVDA_D)
        return cusolverDnDgesvdaStridedBatched_bufferSize(handle,
            jobz, rank, 5, 3, a, lda, stride_a, s,
            stride_s, u, ldu, stride_u, v, ldv, stride_v, lwork, batch_size);
    if (type == GESVDA_C)
        return cusolverDnCgesvdaStridedBatched_bufferSize(handle,
            jobz, rank, 5, 3, a, lda, stride_a, s,
            stride_s, u, ldu, stride_u, v, ldv, stride_v, lwork, batch_size);
    return cusolverDnZgesvdaStridedBatched_bufferSize(handle,
        jobz, rank, 5, 3, a, lda, stride_a, s,
        stride_s, u, ldu, stride_u, v, ldv, stride_v, lwork, batch_size);
}

static cusolverStatus_t solve(cusolverDnHandle_t handle, enum gesvda_type type,
                              cusolverEigMode_t jobz, int rank,
                              const void *a, int lda,
                              long long stride_a, void *s, long long stride_s,
                              void *u, int ldu, long long stride_u, void *v,
                              int ldv, long long stride_v, void *work,
                              int lwork, int *info, double *residual,
                              int batch_size)
{
    if (type == GESVDA_S)
        return cusolverDnSgesvdaStridedBatched(handle, jobz,
            rank, 5, 3, a, lda, stride_a, s, stride_s, u, ldu, stride_u, v,
            ldv, stride_v, work, lwork, info, residual, batch_size);
    if (type == GESVDA_D)
        return cusolverDnDgesvdaStridedBatched(handle, jobz,
            rank, 5, 3, a, lda, stride_a, s, stride_s, u, ldu, stride_u, v,
            ldv, stride_v, work, lwork, info, residual, batch_size);
    if (type == GESVDA_C)
        return cusolverDnCgesvdaStridedBatched(handle, jobz,
            rank, 5, 3, a, lda, stride_a, s, stride_s, u, ldu, stride_u, v,
            ldv, stride_v, work, lwork, info, residual, batch_size);
    return cusolverDnZgesvdaStridedBatched(handle, jobz,
        rank, 5, 3, a, lda, stride_a, s, stride_s, u, ldu, stride_u, v,
        ldv, stride_v, work, lwork, info, residual, batch_size);
}

static int check_case(cusolverDnHandle_t handle, cudaStream_t stream,
                      enum gesvda_type type, cusolverEigMode_t jobz, int rank,
                      int compute_residual)
{
    const int m = 5, n = 3, batch_size = 2;
    const int lda = 7, ldu = 6, ldv = 4;
    const long long stride_a = (long long)lda * n + 3;
    const long long stride_s = rank + 2;
    const long long stride_u = (long long)ldu * rank + 4;
    const long long stride_v = (long long)ldv * rank + 5;
    const size_t width = scalar_width(type), rw = real_width(type);
    const int vectors = jobz == CUSOLVER_EIG_MODE_VECTOR;
    const size_t a_bytes = (size_t)stride_a * batch_size * width;
    const size_t s_bytes = (size_t)stride_s * batch_size * rw;
    const size_t u_bytes = (size_t)stride_u * batch_size * width;
    const size_t v_bytes = (size_t)stride_v * batch_size * width;
    void *host_a = malloc(a_bytes), *host_s = malloc(s_bytes);
    void *host_u = vectors ? malloc(u_bytes) : NULL;
    void *host_v = vectors ? malloc(v_bytes) : NULL;
    void *device_a = NULL, *device_s = NULL, *device_u = NULL;
    void *device_v = NULL, *device_work = NULL;
    int *device_info = NULL;
    double residual[2] = {-1.0, -1.0};
    double *host_residual = compute_residual ? residual : NULL;
    int info[2] = {-1, -1};
    int lwork = -1, passed = 0;
    const double sentinel = 1301.0;
    const double complex padding_value = is_complex(type)
        ? sentinel - I * 71.0 : sentinel;
    char label[64];
    (void)snprintf(label, sizeof(label), "%cgesvda rank=%d",
        type == GESVDA_S ? 'S' : type == GESVDA_D ? 'D' :
        type == GESVDA_C ? 'C' : 'Z', rank);
    if (!host_a || !host_s || (vectors && (!host_u || !host_v))) {
        fprintf(stderr, "FAIL %s host allocation\n", label);
        goto cleanup;
    }
    for (size_t i = 0; i < (size_t)stride_s * batch_size; ++i)
        store_real(host_s, type, i, -sentinel);
    if (vectors) {
        for (size_t i = 0; i < (size_t)stride_u * batch_size; ++i)
            store_scalar(host_u, type, i, padding_value);
        for (size_t i = 0; i < (size_t)stride_v * batch_size; ++i)
            store_scalar(host_v, type, i, padding_value);
    }
    memset(host_a, 0, a_bytes);
    fill_known_matrix(host_a, type, lda, stride_a, 0);
    fill_known_matrix(host_a, type, lda, stride_a, 1);

    CUDA_CALL(cudaMalloc(&device_a, a_bytes));
    CUDA_CALL(cudaMalloc(&device_s, s_bytes));
    if (vectors) {
        CUDA_CALL(cudaMalloc(&device_u, u_bytes));
        CUDA_CALL(cudaMalloc(&device_v, v_bytes));
    }
    CUDA_CALL(cudaMalloc((void **)&device_info, sizeof(info)));
    CUDA_CALL(cudaMemcpy(device_a, host_a, a_bytes, cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(device_s, host_s, s_bytes, cudaMemcpyHostToDevice));
    if (vectors) {
        CUDA_CALL(cudaMemcpy(device_u, host_u, u_bytes, cudaMemcpyHostToDevice));
        CUDA_CALL(cudaMemcpy(device_v, host_v, v_bytes, cudaMemcpyHostToDevice));
    }
    CUDA_CALL(cudaMemset(device_info, 0xff, sizeof(info)));
    SOLVER_CALL(query(handle, type, jobz, rank, device_a, lda, stride_a, device_s,
        stride_s, device_u, ldu, stride_u, device_v, ldv, stride_v, &lwork,
        batch_size));
    if (lwork <= 0) {
        fprintf(stderr, "FAIL %s invalid workspace size %d\n", label, lwork);
        goto cleanup;
    }
    CUDA_CALL(cudaMalloc(&device_work, (size_t)lwork * width));
    SOLVER_CALL(solve(handle, type, jobz, rank, device_a, lda, stride_a, device_s,
        stride_s, device_u, ldu, stride_u, device_v, ldv, stride_v,
        device_work, lwork, device_info, host_residual, batch_size));
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(host_s, device_s, s_bytes, cudaMemcpyDeviceToHost));
    if (vectors) {
        CUDA_CALL(cudaMemcpy(host_u, device_u, u_bytes, cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(host_v, device_v, v_bytes, cudaMemcpyDeviceToHost));
    }
    CUDA_CALL(cudaMemcpy(info, device_info, sizeof(info), cudaMemcpyDeviceToHost));

    const double tolerance = is_fp64(type) ? 2e-8 : 8e-4;
    const double expected[2][3] = {{5.0, 2.5, 0.9}, {4.25, 1.75, 0.65}};
    for (int batch = 0; batch < batch_size; ++batch) {
        if (info[batch] != 0 || (compute_residual &&
            fabs(residual[batch]) > tolerance)) {
            fprintf(stderr, "FAIL %s batch=%d info=%d residual=%.3e\n",
                    label, batch, info[batch],
                    compute_residual ? residual[batch] : -1.0);
            goto cleanup;
        }
        for (int k = 0; k < rank; ++k) {
            const double value = load_real(host_s, type,
                (size_t)batch * stride_s + k);
            if (fabs(value - expected[batch][k]) > tolerance) {
                fprintf(stderr, "FAIL %s batch=%d S[%d]=%.9g expected %.9g\n",
                        label, batch, k, value, expected[batch][k]);
                goto cleanup;
            }
        }
        if (vectors) {
        for (int column = 0; column < rank; ++column) {
            for (int row = 0; row < rank; ++row) {
                double complex dot_u = 0.0, dot_v = 0.0;
                for (int k = 0; k < m; ++k)
                    dot_u += conj(load_scalar(host_u, type,
                        (size_t)batch * stride_u + k + (size_t)row * ldu)) *
                        load_scalar(host_u, type,
                        (size_t)batch * stride_u + k + (size_t)column * ldu);
                for (int k = 0; k < n; ++k)
                    dot_v += conj(load_scalar(host_v, type,
                        (size_t)batch * stride_v + k + (size_t)row * ldv)) *
                        load_scalar(host_v, type,
                        (size_t)batch * stride_v + k + (size_t)column * ldv);
                const double complex expected_dot = row == column ? 1.0 : 0.0;
                if (cabs(dot_u - expected_dot) > tolerance * 4.0 ||
                    cabs(dot_v - expected_dot) > tolerance * 4.0) {
                    fprintf(stderr, "FAIL %s batch=%d vector orthogonality\n",
                            label, batch);
                    goto cleanup;
                }
            }
        }
        for (int column = 0; column < n; ++column) {
            for (int row = 0; row < m; ++row) {
                double complex approximation = 0.0;
                for (int k = 0; k < rank; ++k)
                    approximation += load_scalar(host_u, type,
                        (size_t)batch * stride_u + row + (size_t)k * ldu) *
                        load_real(host_s, type, (size_t)batch * stride_s + k) *
                        conj(load_scalar(host_v, type,
                        (size_t)batch * stride_v + column + (size_t)k * ldv));
                const double complex expected_value_ = expected_element(
                    type, row, column, rank, batch);
                const double error = cabs(approximation - expected_value_);
                if (!isfinite(error) || error > tolerance * 4.0) {
                    fprintf(stderr, "FAIL %s reconstruction error %.3e\n",
                            label, error);
                    goto cleanup;
                }
            }
        }
        for (int k = 0; k < rank; ++k) {
            for (int row = m; row < ldu; ++row)
                if (cabs(load_scalar(host_u, type,
                    (size_t)batch * stride_u + row + (size_t)k * ldu) -
                    padding_value) > tolerance) {
                    fprintf(stderr, "FAIL %s U padding changed\n", label);
                    goto cleanup;
                }
            for (int row = n; row < ldv; ++row)
                if (cabs(load_scalar(host_v, type,
                    (size_t)batch * stride_v + row + (size_t)k * ldv) -
                    padding_value) > tolerance) {
                    fprintf(stderr, "FAIL %s V padding changed\n", label);
                    goto cleanup;
                }
        }
        }
        for (int k = rank; k < stride_s; ++k)
            if (fabs(load_real(host_s, type,
                (size_t)batch * stride_s + k) + sentinel) > tolerance) {
                fprintf(stderr, "FAIL %s S padding changed\n", label);
                goto cleanup;
            }
    }
    printf("PASS %s%s%s\n", label,
           vectors ? " vector" : " values-only",
           compute_residual ? " h_RnrmF" : " no-residual");
    passed = 1;

cleanup:
    if (device_work) cudaFree(device_work);
    if (device_info) cudaFree(device_info);
    if (device_v) cudaFree(device_v);
    if (device_u) cudaFree(device_u);
    if (device_s) cudaFree(device_s);
    if (device_a) cudaFree(device_a);
    free(host_v);
    free(host_u);
    free(host_s);
    free(host_a);
    return passed;
}

int main(void)
{
    cusolverDnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        fprintf(stderr, "FAIL cudaStreamCreate\n");
        return 1;
    }
    if (cusolverDnCreate(&handle) != CUSOLVER_STATUS_SUCCESS ||
        cusolverDnSetStream(handle, stream) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL cuSOLVER handle setup\n");
        cudaStreamDestroy(stream);
        return 1;
    }
    int passed = 1;
    for (enum gesvda_type type = GESVDA_S; type <= GESVDA_Z; ++type) {
        passed &= check_case(handle, stream, type,
            CUSOLVER_EIG_MODE_VECTOR, 3, 1);
        passed &= check_case(handle, stream, type,
            CUSOLVER_EIG_MODE_VECTOR, 2, 1);
        passed &= check_case(handle, stream, type,
            CUSOLVER_EIG_MODE_NOVECTOR, 3, type != GESVDA_S);
    }
    cusolverDnDestroy(handle);
    cudaStreamDestroy(stream);
    if (!passed)
        return 1;
    puts("S/D/C/Z gesvdaStridedBatched passed on the selected CUDA device");
    return 0;
}
