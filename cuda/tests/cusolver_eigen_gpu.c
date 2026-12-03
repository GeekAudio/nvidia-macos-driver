#include <cusolverDn.h>
#include <cuda_runtime_api.h>

#include "cusolver_eigen_fixture.h"
#include "cusolver_eigen_oracle.h"

#include <limits.h>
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
                    cudaGetErrorString(status_));                             \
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

static cudaDataType eigen_matrix_type(int complex_values, int fp64)
{
    if (complex_values)
        return fp64 ? CUDA_C_64F : CUDA_C_32F;
    return fp64 ? CUDA_R_64F : CUDA_R_32F;
}

static cusolverStatus_t query(int generic, int complex_values, int fp64,
                              cusolverDnHandle_t handle,
                              cusolverEigMode_t jobz, cublasFillMode_t uplo,
                              int n, const void *a, int lda, const void *w,
                              int *lwork)
{
    if (generic) {
        size_t device_bytes = SIZE_MAX, host_bytes = SIZE_MAX;
        const cudaDataType type = eigen_matrix_type(complex_values, fp64);
        const cudaDataType eigenvalue_type = eigen_matrix_type(0, fp64);
        cusolverStatus_t status = cusolverDnXsyevd_bufferSize(
            handle, NULL, jobz, uplo, n, type, a, lda, eigenvalue_type,
            w, type, &device_bytes, &host_bytes);
        if (status != CUSOLVER_STATUS_SUCCESS)
            return status;
        const size_t width = nvk_cusolver_eigen_element_size(complex_values, fp64);
        if (host_bytes || device_bytes % width || device_bytes / width > INT_MAX)
            return CUSOLVER_STATUS_INTERNAL_ERROR;
        *lwork = (int)(device_bytes / width);
        return CUSOLVER_STATUS_SUCCESS;
    }
    if (complex_values && fp64)
        return cusolverDnZheevd_bufferSize(handle, jobz, uplo, n,
            (const cuDoubleComplex *)a, lda, (const double *)w, lwork);
    if (complex_values)
        return cusolverDnCheevd_bufferSize(handle, jobz, uplo, n,
            (const cuComplex *)a, lda, (const float *)w, lwork);
    if (fp64)
        return cusolverDnDsyevd_bufferSize(handle, jobz, uplo, n,
            (const double *)a, lda, (const double *)w, lwork);
    return cusolverDnSsyevd_bufferSize(handle, jobz, uplo, n,
        (const float *)a, lda, (const float *)w, lwork);
}

static cusolverStatus_t solve(int generic, int complex_values, int fp64,
                              cusolverDnHandle_t handle,
                              cusolverEigMode_t jobz, cublasFillMode_t uplo,
                              int n, void *a, int lda, void *w, void *work,
                              int lwork, int *info)
{
    if (generic) {
        const size_t width = nvk_cusolver_eigen_element_size(complex_values, fp64);
        const size_t device_bytes = lwork < 0 ? 0 : (size_t)lwork * width;
        const cudaDataType type = eigen_matrix_type(complex_values, fp64);
        const cudaDataType eigenvalue_type = eigen_matrix_type(0, fp64);
        return cusolverDnXsyevd(handle, NULL, jobz, uplo, n, type, a, lda,
            eigenvalue_type, w, type, work, device_bytes, NULL, 0, info);
    }
    if (complex_values && fp64)
        return cusolverDnZheevd(handle, jobz, uplo, n, (cuDoubleComplex *)a,
            lda, (double *)w, (cuDoubleComplex *)work, lwork, info);
    if (complex_values)
        return cusolverDnCheevd(handle, jobz, uplo, n, (cuComplex *)a,
            lda, (float *)w, (cuComplex *)work, lwork, info);
    if (fp64)
        return cusolverDnDsyevd(handle, jobz, uplo, n, (double *)a,
            lda, (double *)w, (double *)work, lwork, info);
    return cusolverDnSsyevd(handle, jobz, uplo, n, (float *)a,
        lda, (float *)w, (float *)work, lwork, info);
}

static double load_real_w(const void *w, int fp64, int index)
{
    return fp64 ? ((const double *)w)[index] : ((const float *)w)[index];
}

static int sentinel_equal(const void *a, int complex_values, int fp64,
                          size_t index)
{
    const double complex value = nvk_cusolver_eigen_load(
        a, complex_values, fp64, index);
    return creal(value) == 1105.25 &&
           (!complex_values || cimag(value) == -905.5);
}

static int check_case(cusolverDnHandle_t handle, cudaStream_t stream,
                      int generic, int complex_values, int fp64, int upper,
                      cusolverEigMode_t jobz, int n, double matrix_scale)
{
    const int lda = n + 2;
    const size_t a_count = (size_t)lda * n;
    const size_t a_width = nvk_cusolver_eigen_element_size(complex_values, fp64);
    const size_t w_width = fp64 ? sizeof(double) : sizeof(float);
    const size_t w_bytes = (size_t)n * w_width;
    const cublasFillMode_t uplo = upper ? CUBLAS_FILL_MODE_UPPER
                                         : CUBLAS_FILL_MODE_LOWER;
    const char *precision = complex_values ? (fp64 ? "Zheevd" : "Cheevd")
                                            : (fp64 ? "Dsyevd" : "Ssyevd");
    char label[96];
    (void)snprintf(label, sizeof(label),
        "%s%s uplo=%s jobz=%d n=%d scale=%.1e", generic ? "Xsyevd " : "", precision,
        upper ? "upper" : "lower", (int)jobz, n, matrix_scale);

    void *host_a = malloc(a_count * a_width);
    void *host_w = calloc((size_t)n, w_width);
    void *device_a = NULL;
    void *device_w = NULL;
    void *device_work = NULL;
    int *device_info = NULL;
    double *values = calloc((size_t)n, sizeof(*values));
    double complex *vectors = calloc((size_t)n * n, sizeof(*vectors));
    double complex *matrix = calloc((size_t)n * n, sizeof(*matrix));
    double complex *source = calloc((size_t)n * n, sizeof(*source));
    int lwork = -1;
    int info = -1;
    int passed = 0;
    if (!host_a || !host_w || !values || !vectors || !matrix || !source) {
        fprintf(stderr, "FAIL %s host allocation\n", label);
        goto cleanup;
    }

    for (size_t index = 0; index < a_count; ++index)
        nvk_cusolver_eigen_store(host_a, complex_values, fp64, index,
                                 1105.25 - I * 905.5);
    nvk_cusolver_eigen_fill_matrix(source, n, matrix_scale);
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < n; ++row) {
            if (upper ? row <= column : row >= column) {
                const size_t index = (size_t)row + (size_t)column * lda;
                nvk_cusolver_eigen_store(host_a, complex_values, fp64, index,
                    source[(size_t)row * n + column]);
            }
        }
    }
    for (int row = 0; row < n; ++row) {
        for (int column = 0; column < n; ++column) {
            const int stored = upper ? row <= column : row >= column;
            source[(size_t)row * n + column] = stored
                ? nvk_cusolver_eigen_load(host_a, complex_values, fp64,
                    (size_t)row + (size_t)column * lda)
                : conj(nvk_cusolver_eigen_load(host_a, complex_values, fp64,
                    (size_t)column + (size_t)row * lda));
        }
    }
    if (!nvk_cusolver_eigen_oracle(host_a, complex_values, fp64, n, lda, upper,
                                   values, vectors, matrix)) {
        fprintf(stderr, "FAIL %s CPU oracle did not converge\n", label);
        goto cleanup;
    }

    CUDA_CALL(cudaMalloc(&device_a, a_count * a_width));
    CUDA_CALL(cudaMalloc(&device_w, w_bytes));
    CUDA_CALL(cudaMalloc((void **)&device_info, sizeof(*device_info)));
    CUDA_CALL(cudaMemcpy(device_a, host_a, a_count * a_width,
                         cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemset(device_info, 0x7f, sizeof(*device_info)));
    SOLVER_CALL(query(generic, complex_values, fp64, handle, jobz, uplo, n,
                      device_a, lda, device_w, &lwork));
    const int expected_lwork = jobz == CUSOLVER_EIG_MODE_VECTOR ? n * n : 1;
    if (lwork != expected_lwork) {
        fprintf(stderr, "FAIL %s workspace query=%d expected=%d\n",
                label, lwork, expected_lwork);
        goto cleanup;
    }
    CUDA_CALL(cudaMalloc(&device_work, (size_t)lwork * a_width));
    SOLVER_CALL(solve(generic, complex_values, fp64, handle, jobz, uplo, n,
                      device_a, lda, device_w, device_work, lwork,
                      device_info));
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(host_w, device_w, w_bytes, cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(host_a, device_a, a_count * a_width,
                         cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    if (info != 0) {
        fprintf(stderr, "FAIL %s devInfo=%d\n", label, info);
        goto cleanup;
    }

    if (solve(generic, complex_values, fp64, handle, jobz, uplo, n, device_a, lda,
              device_w, device_work, expected_lwork - 1,
              device_info) != CUSOLVER_STATUS_INVALID_VALUE) {
        fprintf(stderr, "FAIL %s accepted a short workspace\n", label);
        goto cleanup;
    }
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    if (info != (generic ? -12 : -8)) {
        fprintf(stderr, "FAIL %s short workspace devInfo=%d\n", label, info);
        goto cleanup;
    }

    const double tolerance = fp64 ? 2e-9 : 6e-5;
    double max_value_error = 0.0;
    double eigenvalue_scale = 0.0;
    for (int i = 0; i < n; ++i)
        eigenvalue_scale = fmax(eigenvalue_scale, fabs(values[i]));
    if (eigenvalue_scale == 0.0)
        eigenvalue_scale = 1.0;
    for (int i = 0; i < n; ++i) {
        const double value = load_real_w(host_w, fp64, i);
        if (!isfinite(value)) {
            fprintf(stderr, "FAIL %s nonfinite eigenvalue at %d\n", label, i);
            goto cleanup;
        }
        const double error = fabs(value - values[i]);
        if (error > max_value_error)
            max_value_error = error;
        if (i && value < load_real_w(host_w, fp64, i - 1)) {
            fprintf(stderr, "FAIL %s eigenvalues not ascending\n", label);
            goto cleanup;
        }
    }
    if (max_value_error > tolerance * eigenvalue_scale) {
        fprintf(stderr, "FAIL %s eigenvalue error=%.3e\n", label, max_value_error);
        goto cleanup;
    }

    double norm_a = 0.0;
    double residual = 0.0;
    double orthogonality = 0.0;
    if (jobz == CUSOLVER_EIG_MODE_VECTOR) {
        for (int row = 0; row < n; ++row) {
            for (int column = 0; column < n; ++column) {
                const size_t index = (size_t)row + (size_t)column * lda;
                const double complex value = nvk_cusolver_eigen_load(
                    host_a, complex_values, fp64, index);
                norm_a += creal(source[(size_t)row * n + column] *
                                conj(source[(size_t)row * n + column]));
                double complex product = 0.0;
                for (int inner = 0; inner < n; ++inner) {
                    const double complex source_value =
                        source[(size_t)row * n + inner];
                    const double complex vector_value = nvk_cusolver_eigen_load(
                        host_a, complex_values, fp64,
                        (size_t)inner + (size_t)column * lda);
                    product += source_value * vector_value;
                }
                const double complex difference = product -
                    load_real_w(host_w, fp64, column) * value;
                residual += creal(difference * conj(difference));

                double complex dot = 0.0;
                for (int inner = 0; inner < n; ++inner) {
                    const double complex left = nvk_cusolver_eigen_load(
                        host_a, complex_values, fp64,
                        (size_t)inner + (size_t)row * lda);
                    const double complex right = nvk_cusolver_eigen_load(
                        host_a, complex_values, fp64,
                        (size_t)inner + (size_t)column * lda);
                    dot += conj(left) * right;
                }
                if (row == column)
                    dot -= 1.0;
                const double error = cabs(dot);
                if (error > orthogonality)
                    orthogonality = error;
            }
        }
        residual = sqrt(residual) / (norm_a > 0.0 ? sqrt(norm_a) : 1.0);
        if (!isfinite(residual) || residual > tolerance || orthogonality > tolerance) {
            fprintf(stderr, "FAIL %s residual/orth=%.3e/%.3e\n", label,
                    residual, orthogonality);
            goto cleanup;
        }
    }

    for (int column = 0; column < n; ++column) {
        for (int row = n; row < lda; ++row) {
            if (!sentinel_equal(host_a, complex_values, fp64,
                                (size_t)row + (size_t)column * lda)) {
                fprintf(stderr, "FAIL %s A padding changed\n", label);
                goto cleanup;
            }
        }
    }
    printf("PASS %s max-eigen-error=%.3e residual=%.3e orth=%.3e\n",
           label, max_value_error, residual, orthogonality);
    passed = 1;

cleanup:
    if (device_info)
        (void)cudaFree(device_info);
    if (device_work)
        (void)cudaFree(device_work);
    if (device_w)
        (void)cudaFree(device_w);
    if (device_a)
        (void)cudaFree(device_a);
    free(source);
    free(matrix);
    free(vectors);
    free(values);
    free(host_w);
    free(host_a);
    return passed;
}

int main(void)
{
    const char *label = "cusolver_eigen";
    cusolverDnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    if (cusolverDnCreate(&handle) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL %s handle creation\n", label);
        return 1;
    }
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        cusolverDnSetStream(handle, stream) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL %s stream setup\n", label);
        (void)cusolverDnDestroy(handle);
        return 1;
    }

    int passed = 1;
    const int sizes[] = {1, 2, 5};
    const double scales[] = {1e-12, 1.0, 1e12, 1e38};
    for (int complex_values = 0; complex_values <= 1; ++complex_values)
        for (int fp64 = 0; fp64 <= 1; ++fp64)
            for (int upper = 0; upper <= 1; ++upper)
                for (int vector = 0; vector <= 1; ++vector) {
                    for (size_t size = 0; size < sizeof(sizes) / sizeof(sizes[0]);
                         ++size) {
                        const size_t scale_count = sizes[size] == 2
                            ? sizeof(scales) / sizeof(scales[0]) : 1;
                        for (size_t scale = 0; scale < scale_count; ++scale)
                            passed &= check_case(handle, stream, 0, complex_values,
                                fp64, upper, vector ? CUSOLVER_EIG_MODE_VECTOR
                                                    : CUSOLVER_EIG_MODE_NOVECTOR,
                                sizes[size], scales[scale]);
                    }
                }
    for (int complex_values = 0; complex_values <= 1; ++complex_values)
        for (int fp64 = 0; fp64 <= 1; ++fp64) {
            passed &= check_case(handle, stream, 1, complex_values, fp64, 1,
                                 CUSOLVER_EIG_MODE_VECTOR, 5, 1.0);
            passed &= check_case(handle, stream, 1, complex_values, fp64, 0,
                                 CUSOLVER_EIG_MODE_NOVECTOR, 2, 1e-12);
            passed &= check_case(handle, stream, 1, complex_values, fp64, 0,
                                 CUSOLVER_EIG_MODE_VECTOR, 64, 1.0);
        }
    (void)cudaStreamSynchronize(stream);
    (void)cudaStreamDestroy(stream);
    (void)cusolverDnDestroy(handle);
    return passed ? 0 : 1;
}
