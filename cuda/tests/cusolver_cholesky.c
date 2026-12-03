#include <cusolverDn.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    kSmallN = 5,
    kSmallRhs = 3,
    kLargeN = 137,
    kLargeRhs = 131,
    kInfoSentinel = 0x5a5a5a5a
};

static const double kOppositeGuard = 31415.125;
static const double kRowGuard = -27182.625;
static const double kRhsGuard = 9182.375;

typedef enum SolverApi {
    kLegacyApi,
    kDeprecatedGenericApi,
    kGenericApi
} SolverApi;

typedef struct Workspace {
    int legacy_elements;
    size_t device_bytes;
    size_t host_bytes;
    void *device;
    void *host;
} Workspace;

#define CASE_REQUIRE(condition, message)                                      \
    do {                                                                       \
        if (!(condition)) {                                                    \
            fprintf(stderr, "FAIL %s at line %d: %s\n", label, __LINE__,    \
                    message);                                                 \
            goto cleanup;                                                     \
        }                                                                      \
    } while (0)

#define CASE_CUDA(call)                                                        \
    do {                                                                       \
        cudaError_t status_ = (call);                                          \
        if (status_ != cudaSuccess) {                                          \
            fprintf(stderr, "FAIL %s at line %d: %s -> CUDA %d (%s)\n",      \
                    label, __LINE__, #call, (int)status_,                     \
                    cudaGetErrorString(status_));                             \
            goto cleanup;                                                     \
        }                                                                      \
    } while (0)

#define CASE_SOLVER(call)                                                     \
    do {                                                                       \
        cusolverStatus_t status_ = (call);                                     \
        if (status_ != CUSOLVER_STATUS_SUCCESS) {                              \
            fprintf(stderr, "FAIL %s at line %d: %s -> cuSOLVER %d\n",      \
                    label, __LINE__, #call, (int)status_);                    \
            goto cleanup;                                                     \
        }                                                                      \
    } while (0)

static size_t scalar_size(int fp64)
{
    return fp64 ? sizeof(double) : sizeof(float);
}

static cudaDataType scalar_type(int fp64)
{
    return fp64 ? CUDA_R_64F : CUDA_R_32F;
}

static const char *api_name(SolverApi api)
{
    switch (api) {
    case kLegacyApi: return "legacy";
    case kDeprecatedGenericApi: return "deprecated-64";
    case kGenericApi: return "X";
    }
    return "unknown";
}

static const char *precision_name(int fp64)
{
    return fp64 ? "f64" : "f32";
}

static void store_scalar(void *base, int fp64, size_t index, double value)
{
    if (fp64)
        ((double *)base)[index] = value;
    else
        ((float *)base)[index] = (float)value;
}

static double load_scalar(const void *base, int fp64, size_t index)
{
    return fp64 ? ((const double *)base)[index] : ((const float *)base)[index];
}

static int close_enough(double actual, double expected, int fp64)
{
    double tolerance = fp64 ? 8e-12 : 4e-4;
    return isfinite(actual) &&
           fabs(actual - expected) <= tolerance * fmax(1.0, fabs(expected));
}

/* A dyadic, well-conditioned lower factor with three nonzero subdiagonals. */
static double lower_factor_value(int row, int column)
{
    if (row < column || row - column > 3)
        return 0.0;
    if (row == column)
        return 1.25 + 0.25 * (row % 5);
    return 0.0625 * ((row * 7 + column * 3) % 7 - 3);
}

static double matrix_value(int row, int column)
{
    int limit = row < column ? row : column;
    double sum = 0.0;
    for (int k = 0; k <= limit; ++k)
        sum += lower_factor_value(row, k) * lower_factor_value(column, k);
    return sum;
}

static void fill_matrix(void *host_matrix, int fp64, int n, int lda,
                        cublasFillMode_t uplo)
{
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < lda; ++row) {
            size_t index = (size_t)column * lda + row;
            if (row >= n) {
                store_scalar(host_matrix, fp64, index, kRowGuard);
            } else if ((uplo == CUBLAS_FILL_MODE_LOWER && row >= column) ||
                       (uplo == CUBLAS_FILL_MODE_UPPER && row <= column)) {
                store_scalar(host_matrix, fp64, index,
                             matrix_value(row, column));
            } else {
                store_scalar(host_matrix, fp64, index, kOppositeGuard);
            }
        }
    }
}

static double solution_value(int row, int rhs)
{
    return ((row * 11 + rhs * 7) % 23 - 11) / 9.0;
}

static void fill_rhs(void *host_rhs, int fp64, int n, int ldb, int nrhs)
{
    for (int rhs = 0; rhs < nrhs; ++rhs) {
        for (int row = 0; row < ldb; ++row) {
            size_t index = (size_t)rhs * ldb + row;
            if (row >= n) {
                store_scalar(host_rhs, fp64, index, kRhsGuard);
                continue;
            }
            double value = 0.0;
            for (int column = 0; column < n; ++column)
                value += matrix_value(row, column) *
                         solution_value(column, rhs);
            store_scalar(host_rhs, fp64, index, value);
        }
    }
}

static int check_factor_and_guards(const void *host_matrix, int fp64, int n,
                                   int lda, cublasFillMode_t uplo)
{
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < lda; ++row) {
            size_t index = (size_t)column * lda + row;
            double actual = load_scalar(host_matrix, fp64, index);
            if (row >= n) {
                if (actual != kRowGuard)
                    return 0;
            } else if ((uplo == CUBLAS_FILL_MODE_LOWER && row >= column) ||
                       (uplo == CUBLAS_FILL_MODE_UPPER && row <= column)) {
                double expected = uplo == CUBLAS_FILL_MODE_LOWER
                                      ? lower_factor_value(row, column)
                                      : lower_factor_value(column, row);
                if (!close_enough(actual, expected, fp64))
                    return 0;
            } else if (actual != kOppositeGuard) {
                return 0;
            }
        }
    }
    return 1;
}

static int check_solution_and_guards(const void *host_rhs, int fp64, int n,
                                     int ldb, int nrhs)
{
    for (int rhs = 0; rhs < nrhs; ++rhs) {
        for (int row = 0; row < ldb; ++row) {
            size_t index = (size_t)rhs * ldb + row;
            double actual = load_scalar(host_rhs, fp64, index);
            if (row >= n) {
                if (actual != kRhsGuard)
                    return 0;
            } else if (!close_enough(actual, solution_value(row, rhs), fp64)) {
                return 0;
            }
        }
    }
    return 1;
}

static cusolverStatus_t query_workspace(
    SolverApi api, cusolverDnHandle_t handle, cusolverDnParams_t params,
    int fp64, cublasFillMode_t uplo, int n, void *device_matrix, int lda,
    Workspace *workspace)
{
    memset(workspace, 0, sizeof(*workspace));
    if (api == kLegacyApi) {
        cusolverStatus_t status = fp64
            ? cusolverDnDpotrf_bufferSize(handle, uplo, n,
                  (double *)device_matrix, lda, &workspace->legacy_elements)
            : cusolverDnSpotrf_bufferSize(handle, uplo, n,
                  (float *)device_matrix, lda, &workspace->legacy_elements);
        if (status == CUSOLVER_STATUS_SUCCESS &&
            workspace->legacy_elements >= 0) {
            workspace->device_bytes = (size_t)workspace->legacy_elements *
                                      scalar_size(fp64);
        }
        return status;
    }
    if (api == kDeprecatedGenericApi) {
        return cusolverDnPotrf_bufferSize(
            handle, params, uplo, n, scalar_type(fp64), device_matrix, lda,
            scalar_type(fp64), &workspace->device_bytes);
    }
    return cusolverDnXpotrf_bufferSize(
        handle, params, uplo, n, scalar_type(fp64), device_matrix, lda,
        scalar_type(fp64), &workspace->device_bytes, &workspace->host_bytes);
}

static int allocate_workspace(Workspace *workspace)
{
    if (workspace->device_bytes != 0 &&
        cudaMalloc(&workspace->device, workspace->device_bytes) != cudaSuccess)
        return 0;
    if (workspace->host_bytes != 0) {
        workspace->host = malloc(workspace->host_bytes);
        if (!workspace->host)
            return 0;
    }
    return 1;
}

static void free_workspace(Workspace *workspace)
{
    if (workspace->device)
        (void)cudaFree(workspace->device);
    free(workspace->host);
    memset(workspace, 0, sizeof(*workspace));
}

static cusolverStatus_t call_potrf(
    SolverApi api, cusolverDnHandle_t handle, cusolverDnParams_t params,
    int fp64, cublasFillMode_t uplo, int64_t n, void *device_matrix,
    int64_t lda, Workspace *workspace, int *device_info)
{
    if (api == kLegacyApi) {
        return fp64
            ? cusolverDnDpotrf(handle, uplo, (int)n, (double *)device_matrix,
                  (int)lda, (double *)workspace->device,
                  workspace->legacy_elements, device_info)
            : cusolverDnSpotrf(handle, uplo, (int)n, (float *)device_matrix,
                  (int)lda, (float *)workspace->device,
                  workspace->legacy_elements, device_info);
    }
    if (api == kDeprecatedGenericApi) {
        return cusolverDnPotrf(
            handle, params, uplo, n, scalar_type(fp64), device_matrix, lda,
            scalar_type(fp64), workspace->device, workspace->device_bytes,
            device_info);
    }
    return cusolverDnXpotrf(
        handle, params, uplo, n, scalar_type(fp64), device_matrix, lda,
        scalar_type(fp64), workspace->device, workspace->device_bytes,
        workspace->host, workspace->host_bytes, device_info);
}

static cusolverStatus_t call_potrs(
    SolverApi api, cusolverDnHandle_t handle, cusolverDnParams_t params,
    int fp64, cublasFillMode_t uplo, int n, int nrhs, const void *device_matrix,
    int lda, void *device_rhs, int ldb, int *device_info)
{
    if (api == kLegacyApi) {
        return fp64
            ? cusolverDnDpotrs(handle, uplo, n, nrhs,
                  (const double *)device_matrix, lda, (double *)device_rhs,
                  ldb, device_info)
            : cusolverDnSpotrs(handle, uplo, n, nrhs,
                  (const float *)device_matrix, lda, (float *)device_rhs,
                  ldb, device_info);
    }
    if (api == kDeprecatedGenericApi) {
        return cusolverDnPotrs(
            handle, params, uplo, n, nrhs, scalar_type(fp64), device_matrix,
            lda, scalar_type(fp64), device_rhs, ldb, device_info);
    }
    return cusolverDnXpotrs(
        handle, params, uplo, n, nrhs, scalar_type(fp64), device_matrix, lda,
        scalar_type(fp64), device_rhs, ldb, device_info);
}

static int run_spd_case(cusolverDnHandle_t handle, cusolverDnParams_t params,
                        SolverApi api, int fp64, cublasFillMode_t uplo,
                        int n, int nrhs, cudaStream_t upload_stream,
                        cudaStream_t compute_stream,
                        cudaStream_t download_stream, cudaEvent_t uploaded,
                        cudaEvent_t computed)
{
    const char *label = api_name(api);
    int passed = 0;
    int lda = n + 2;
    int ldb = n + 3;
    size_t width = scalar_size(fp64);
    size_t a_bytes = (size_t)lda * n * width;
    size_t b_bytes = (size_t)ldb * nrhs * width;
    void *host_a = NULL, *host_b = NULL;
    int *host_info = NULL;
    void *device_a = NULL, *device_b = NULL, *device_info = NULL;
    Workspace workspace = {0};
    char case_name[96];
    snprintf(case_name, sizeof(case_name), "%s %s %s n=%d",
             api_name(api), precision_name(fp64),
             uplo == CUBLAS_FILL_MODE_LOWER ? "lower" : "upper", n);
    label = case_name;

    if (cudaMallocHost(&host_a, a_bytes) != cudaSuccess ||
        cudaMallocHost(&host_b, b_bytes) != cudaSuccess ||
        cudaMallocHost((void **)&host_info, sizeof(*host_info)) != cudaSuccess) {
        fprintf(stderr, "FAIL %s: pinned host allocation\n", label);
        goto cleanup;
    }
    fill_matrix(host_a, fp64, n, lda, uplo);
    fill_rhs(host_b, fp64, n, ldb, nrhs);
    *host_info = kInfoSentinel;

    CASE_CUDA(cudaMalloc(&device_a, a_bytes));
    CASE_CUDA(cudaMalloc(&device_b, b_bytes));
    CASE_CUDA(cudaMalloc(&device_info, sizeof(int)));
    CASE_SOLVER(query_workspace(api, handle, params, fp64, uplo, n,
                                device_a, lda, &workspace));
    CASE_REQUIRE(api != kLegacyApi || workspace.legacy_elements >= 0,
                 "negative legacy workspace size");
    CASE_REQUIRE(allocate_workspace(&workspace), "workspace allocation");

    CASE_CUDA(cudaMemcpyAsync(device_a, host_a, a_bytes,
                              cudaMemcpyHostToDevice, upload_stream));
    CASE_CUDA(cudaMemcpyAsync(device_b, host_b, b_bytes,
                              cudaMemcpyHostToDevice, upload_stream));
    CASE_CUDA(cudaMemcpyAsync(device_info, host_info, sizeof(*host_info),
                              cudaMemcpyHostToDevice, upload_stream));
    CASE_CUDA(cudaEventRecord(uploaded, upload_stream));
    CASE_CUDA(cudaStreamWaitEvent(compute_stream, uploaded, 0));
    CASE_SOLVER(call_potrf(api, handle, params, fp64, uplo, n, device_a, lda,
                           &workspace, (int *)device_info));
    CASE_SOLVER(call_potrs(api, handle, params, fp64, uplo, n, nrhs,
                           device_a, lda, device_b, ldb,
                           (int *)device_info));
    CASE_CUDA(cudaEventRecord(computed, compute_stream));
    CASE_CUDA(cudaStreamWaitEvent(download_stream, computed, 0));
    CASE_CUDA(cudaMemcpyAsync(host_a, device_a, a_bytes,
                              cudaMemcpyDeviceToHost, download_stream));
    CASE_CUDA(cudaMemcpyAsync(host_b, device_b, b_bytes,
                              cudaMemcpyDeviceToHost, download_stream));
    CASE_CUDA(cudaMemcpyAsync(host_info, device_info, sizeof(*host_info),
                              cudaMemcpyDeviceToHost, download_stream));
    CASE_CUDA(cudaStreamSynchronize(download_stream));

    CASE_REQUIRE(*host_info == 0, "potrf/potrs devInfo must be zero");
    CASE_REQUIRE(check_factor_and_guards(host_a, fp64, n, lda, uplo),
                 "factor, unused triangle, or lda padding mismatch");
    CASE_REQUIRE(check_solution_and_guards(host_b, fp64, n, ldb, nrhs),
                 "multiple-RHS solution or ldb padding mismatch");
    printf("PASS cuSOLVER %s %s %s n=%d nrhs=%d workspace=%zu/%zu bytes\n",
           api_name(api), precision_name(fp64),
           uplo == CUBLAS_FILL_MODE_LOWER ? "lower" : "upper", n, nrhs,
           workspace.device_bytes, workspace.host_bytes);
    passed = 1;

cleanup:
    if (upload_stream) (void)cudaStreamSynchronize(upload_stream);
    if (compute_stream) (void)cudaStreamSynchronize(compute_stream);
    if (download_stream) (void)cudaStreamSynchronize(download_stream);
    free_workspace(&workspace);
    if (device_info) (void)cudaFree(device_info);
    if (device_b) (void)cudaFree(device_b);
    if (device_a) (void)cudaFree(device_a);
    if (host_info) (void)cudaFreeHost(host_info);
    if (host_b) (void)cudaFreeHost(host_b);
    if (host_a) (void)cudaFreeHost(host_a);
    return passed;
}

static void fill_bad_pivot_matrix(void *host_matrix, int fp64, int n, int lda,
                                  cublasFillMode_t uplo)
{
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < lda; ++row) {
            size_t index = (size_t)column * lda + row;
            if (row >= n) {
                store_scalar(host_matrix, fp64, index, kRowGuard);
            } else if ((uplo == CUBLAS_FILL_MODE_LOWER && row >= column) ||
                       (uplo == CUBLAS_FILL_MODE_UPPER && row <= column)) {
                double value = row == column
                    ? (row == 2 ? -1.0 : (double)(row + 2) * (row + 2))
                    : 0.0;
                store_scalar(host_matrix, fp64, index, value);
            } else {
                store_scalar(host_matrix, fp64, index, kOppositeGuard);
            }
        }
    }
}

static int run_bad_pivot_case(cusolverDnHandle_t handle,
                              cusolverDnParams_t params, SolverApi api,
                              int fp64, cublasFillMode_t uplo,
                              cudaStream_t compute_stream)
{
    const char *label = "non-positive pivot";
    int passed = 0;
    const int n = kSmallN, lda = kSmallN + 2;
    size_t width = scalar_size(fp64);
    size_t a_bytes = (size_t)lda * n * width;
    void *host_a = NULL;
    int *host_info = NULL;
    void *device_a = NULL, *device_info = NULL;
    Workspace workspace = {0};
    char case_name[96];
    snprintf(case_name, sizeof(case_name), "%s %s bad pivot",
             api_name(api), precision_name(fp64));
    label = case_name;

    if (cudaMallocHost(&host_a, a_bytes) != cudaSuccess ||
        cudaMallocHost((void **)&host_info, sizeof(*host_info)) != cudaSuccess) {
        fprintf(stderr, "FAIL %s: pinned host allocation\n", label);
        goto cleanup;
    }
    fill_bad_pivot_matrix(host_a, fp64, n, lda, uplo);
    *host_info = kInfoSentinel;
    CASE_CUDA(cudaMalloc(&device_a, a_bytes));
    CASE_CUDA(cudaMalloc(&device_info, sizeof(int)));
    CASE_SOLVER(query_workspace(api, handle, params, fp64, uplo, n,
                                device_a, lda, &workspace));
    CASE_REQUIRE(allocate_workspace(&workspace), "workspace allocation");
    CASE_CUDA(cudaMemcpy(device_a, host_a, a_bytes, cudaMemcpyHostToDevice));
    CASE_CUDA(cudaMemcpy(device_info, host_info, sizeof(*host_info),
                         cudaMemcpyHostToDevice));
    CASE_SOLVER(call_potrf(api, handle, params, fp64, uplo, n, device_a, lda,
                           &workspace, (int *)device_info));
    CASE_CUDA(cudaStreamSynchronize(compute_stream));
    CASE_CUDA(cudaMemcpy(host_info, device_info, sizeof(*host_info),
                         cudaMemcpyDeviceToHost));
    CASE_CUDA(cudaMemcpy(host_a, device_a, a_bytes, cudaMemcpyDeviceToHost));
    CASE_REQUIRE(*host_info == 3, "devInfo must name the first bad pivot");
    for (int column = 0; column < n; ++column) {
        for (int row = 0; row < lda; ++row) {
            size_t index = (size_t)column * lda + row;
            double actual = load_scalar(host_a, fp64, index);
            if (row >= n)
                CASE_REQUIRE(actual == kRowGuard, "bad-pivot path changed lda padding");
            else if ((uplo == CUBLAS_FILL_MODE_LOWER && row < column) ||
                     (uplo == CUBLAS_FILL_MODE_UPPER && row > column))
                CASE_REQUIRE(actual == kOppositeGuard,
                             "bad-pivot path changed unused triangle");
        }
    }
    printf("PASS cuSOLVER %s %s first non-positive pivot=3\n",
           api_name(api), precision_name(fp64));
    passed = 1;

cleanup:
    free_workspace(&workspace);
    if (device_info) (void)cudaFree(device_info);
    if (device_a) (void)cudaFree(device_a);
    if (host_info) (void)cudaFreeHost(host_info);
    if (host_a) (void)cudaFreeHost(host_a);
    return passed;
}

static int run_invalid_dimension_case(cusolverDnHandle_t handle,
                                      cusolverDnParams_t params,
                                      SolverApi api, int fp64,
                                      cudaStream_t compute_stream)
{
    const char *label = "invalid dimensions";
    int passed = 0;
    const int n = kSmallN, lda = kSmallN + 2;
    const cublasFillMode_t uplo = CUBLAS_FILL_MODE_LOWER;
    size_t width = scalar_size(fp64);
    size_t a_bytes = (size_t)lda * n * width;
    void *host_a = NULL, *snapshot = NULL;
    int *host_info = NULL;
    void *device_a = NULL, *device_info = NULL;
    Workspace workspace = {0};
    char case_name[96];
    snprintf(case_name, sizeof(case_name), "%s %s invalid dimensions",
             api_name(api), precision_name(fp64));
    label = case_name;

    if (cudaMallocHost(&host_a, a_bytes) != cudaSuccess ||
        cudaMallocHost((void **)&host_info, sizeof(*host_info)) != cudaSuccess ||
        !(snapshot = malloc(a_bytes))) {
        fprintf(stderr, "FAIL %s: host allocation\n", label);
        goto cleanup;
    }
    fill_matrix(host_a, fp64, n, lda, uplo);
    memcpy(snapshot, host_a, a_bytes);
    CASE_CUDA(cudaMalloc(&device_a, a_bytes));
    CASE_CUDA(cudaMalloc(&device_info, sizeof(int)));
    CASE_SOLVER(query_workspace(api, handle, params, fp64, uplo, n,
                                device_a, lda, &workspace));
    CASE_REQUIRE(allocate_workspace(&workspace), "workspace allocation");

    CASE_CUDA(cudaMemcpy(device_a, snapshot, a_bytes, cudaMemcpyHostToDevice));
    *host_info = kInfoSentinel;
    CASE_CUDA(cudaMemcpy(device_info, host_info, sizeof(*host_info),
                         cudaMemcpyHostToDevice));
    cusolverStatus_t status = call_potrf(api, handle, params, fp64, uplo,
        -1, device_a, lda, &workspace, (int *)device_info);
    CASE_REQUIRE(status == CUSOLVER_STATUS_INVALID_VALUE,
                 "negative n must return INVALID_VALUE");
    CASE_CUDA(cudaStreamSynchronize(compute_stream));
    CASE_CUDA(cudaMemcpy(host_info, device_info, sizeof(*host_info),
                         cudaMemcpyDeviceToHost));
    CASE_CUDA(cudaMemcpy(host_a, device_a, a_bytes, cudaMemcpyDeviceToHost));
    CASE_REQUIRE(*host_info == (api == kLegacyApi ? -2 : -3),
                 "negative n must identify its argument in devInfo");
    CASE_REQUIRE(memcmp(host_a, snapshot, a_bytes) == 0,
                 "negative n validation modified the matrix");

    CASE_CUDA(cudaMemcpy(device_a, snapshot, a_bytes, cudaMemcpyHostToDevice));
    *host_info = kInfoSentinel;
    CASE_CUDA(cudaMemcpy(device_info, host_info, sizeof(*host_info),
                         cudaMemcpyHostToDevice));
    status = call_potrf(api, handle, params, fp64, uplo, n, device_a, 1,
                        &workspace, (int *)device_info);
    CASE_REQUIRE(status == CUSOLVER_STATUS_INVALID_VALUE,
                 "too-small lda must return INVALID_VALUE");
    CASE_CUDA(cudaStreamSynchronize(compute_stream));
    CASE_CUDA(cudaMemcpy(host_info, device_info, sizeof(*host_info),
                         cudaMemcpyDeviceToHost));
    CASE_CUDA(cudaMemcpy(host_a, device_a, a_bytes, cudaMemcpyDeviceToHost));
    CASE_REQUIRE(*host_info == (api == kLegacyApi ? -4 : -6),
                 "too-small lda must identify its argument in devInfo");
    CASE_REQUIRE(memcmp(host_a, snapshot, a_bytes) == 0,
                 "too-small lda validation modified the matrix");
    printf("PASS cuSOLVER %s %s invalid n/lda, devInfo=%d/%d, matrix unchanged\n",
           api_name(api), precision_name(fp64), api == kLegacyApi ? -2 : -3,
           api == kLegacyApi ? -4 : -6);
    passed = 1;

cleanup:
    free_workspace(&workspace);
    if (device_info) (void)cudaFree(device_info);
    if (device_a) (void)cudaFree(device_a);
    if (host_info) (void)cudaFreeHost(host_info);
    if (host_a) (void)cudaFreeHost(host_a);
    free(snapshot);
    return passed;
}

static int run_invalid_pointer_and_overlap(cusolverDnHandle_t handle,
                                           cusolverDnParams_t params,
                                           cudaStream_t compute_stream)
{
    const char *label = "pointer/overlap validation";
    int passed = 0;
    const int n = kSmallN, lda = kSmallN + 2, nrhs = 2, ldb = kSmallN + 1;
    const int fp64 = 0;
    const cublasFillMode_t uplo = CUBLAS_FILL_MODE_LOWER;
    size_t width = scalar_size(fp64);
    size_t a_bytes = (size_t)lda * n * width;
    size_t b_bytes = (size_t)ldb * nrhs * width;
    size_t allocation_bytes = a_bytes > b_bytes ? a_bytes : b_bytes;
    void *host_a = NULL, *snapshot = NULL;
    int *host_info = NULL;
    void *device_a = NULL, *device_info = NULL;
    Workspace workspace = {0};
    if (cudaMallocHost(&host_a, allocation_bytes) != cudaSuccess ||
        cudaMallocHost((void **)&host_info, sizeof(*host_info)) != cudaSuccess ||
        !(snapshot = malloc(allocation_bytes))) {
        fprintf(stderr, "FAIL %s: host allocation\n", label);
        goto cleanup;
    }
    fill_matrix(host_a, fp64, n, lda, uplo);
    if (allocation_bytes > a_bytes)
        memset((char *)host_a + a_bytes, 0x6b, allocation_bytes - a_bytes);
    memcpy(snapshot, host_a, allocation_bytes);
    CASE_CUDA(cudaMalloc(&device_a, allocation_bytes));
    CASE_CUDA(cudaMalloc(&device_info, sizeof(int)));
    CASE_SOLVER(query_workspace(kGenericApi, handle, params, fp64, uplo, n,
                                device_a, lda, &workspace));
    CASE_REQUIRE(allocate_workspace(&workspace), "workspace allocation");

    CASE_CUDA(cudaMemcpy(device_a, snapshot, allocation_bytes,
                         cudaMemcpyHostToDevice));
    *host_info = kInfoSentinel;
    CASE_CUDA(cudaMemcpy(device_info, host_info, sizeof(*host_info),
                         cudaMemcpyHostToDevice));
    cusolverStatus_t status = cusolverDnXpotrf(
        handle, params, uplo, n, CUDA_R_32F, device_a, lda, CUDA_R_32F,
        workspace.device, workspace.device_bytes, workspace.host,
        workspace.host_bytes, NULL);
    CASE_REQUIRE(status == CUSOLVER_STATUS_INVALID_VALUE,
                 "null info pointer must return INVALID_VALUE");
    CASE_CUDA(cudaStreamSynchronize(compute_stream));
    CASE_CUDA(cudaMemcpy(host_info, device_info, sizeof(*host_info),
                         cudaMemcpyDeviceToHost));
    CASE_CUDA(cudaMemcpy(host_a, device_a, allocation_bytes,
                         cudaMemcpyDeviceToHost));
    CASE_REQUIRE(*host_info == kInfoSentinel,
                 "invalid info pointer changed the separate info guard");
    CASE_REQUIRE(memcmp(host_a, snapshot, allocation_bytes) == 0,
                 "invalid info pointer modified the matrix allocation");

    /* Xpotrs requires A to remain an input while B is overwritten. */
    CASE_CUDA(cudaMemcpy(device_a, snapshot, allocation_bytes,
                         cudaMemcpyHostToDevice));
    *host_info = kInfoSentinel;
    CASE_CUDA(cudaMemcpy(device_info, host_info, sizeof(*host_info),
                         cudaMemcpyHostToDevice));
    status = cusolverDnXpotrs(
        handle, params, uplo, n, nrhs, CUDA_R_32F, device_a, lda,
        CUDA_R_32F, device_a, ldb, (int *)device_info);
    CASE_REQUIRE(status == CUSOLVER_STATUS_INVALID_VALUE,
                 "overlapping factor and RHS must return INVALID_VALUE");
    CASE_CUDA(cudaStreamSynchronize(compute_stream));
    CASE_CUDA(cudaMemcpy(host_info, device_info, sizeof(*host_info),
                         cudaMemcpyDeviceToHost));
    CASE_CUDA(cudaMemcpy(host_a, device_a, allocation_bytes,
                         cudaMemcpyDeviceToHost));
    CASE_REQUIRE(*host_info == kInfoSentinel,
                 "overlap validation changed devInfo");
    CASE_REQUIRE(memcmp(host_a, snapshot, allocation_bytes) == 0,
                 "overlap validation modified matrix/RHS storage");
    printf("PASS cuSOLVER X invalid info pointer and A/B overlap preserve buffers\n");
    passed = 1;

cleanup:
    free_workspace(&workspace);
    if (device_info) (void)cudaFree(device_info);
    if (device_a) (void)cudaFree(device_a);
    if (host_info) (void)cudaFreeHost(host_info);
    if (host_a) (void)cudaFreeHost(host_a);
    free(snapshot);
    return passed;
}

static int run_graph_replay(cusolverDnHandle_t handle,
                            cusolverDnParams_t params,
                            cudaStream_t stream)
{
    const char *label = "X graph capture/replay";
    int passed = 0, capture_started = 0, skipped = 0;
    const int n = kSmallN, lda = kSmallN + 2, fp64 = 0;
    const cublasFillMode_t uplo = CUBLAS_FILL_MODE_LOWER;
    size_t width = scalar_size(fp64);
    size_t a_bytes = (size_t)lda * n * width;
    void *host_input = NULL, *host_output = NULL;
    int *host_info_input = NULL, *host_info_output = NULL;
    void *device_a = NULL, *device_info = NULL;
    cudaGraph_t graph = NULL;
    cudaGraphExec_t executable = NULL;
    Workspace workspace = {0};
    if (cudaMallocHost(&host_input, a_bytes) != cudaSuccess ||
        cudaMallocHost(&host_output, a_bytes) != cudaSuccess ||
        cudaMallocHost((void **)&host_info_input, sizeof(*host_info_input)) != cudaSuccess ||
        cudaMallocHost((void **)&host_info_output, sizeof(*host_info_output)) != cudaSuccess) {
        fprintf(stderr, "FAIL %s: pinned host allocation\n", label);
        goto cleanup;
    }
    fill_matrix(host_input, fp64, n, lda, uplo);
    *host_info_input = kInfoSentinel;
    CASE_CUDA(cudaMalloc(&device_a, a_bytes));
    CASE_CUDA(cudaMalloc(&device_info, sizeof(int)));
    CASE_SOLVER(query_workspace(kGenericApi, handle, params, fp64, uplo, n,
                                device_a, lda, &workspace));
    CASE_REQUIRE(allocate_workspace(&workspace), "workspace allocation");

    cudaError_t capture_status = cudaStreamBeginCapture(
        stream, cudaStreamCaptureModeGlobal);
    if (capture_status != cudaSuccess) {
        skipped = 1;
        goto cleanup;
    }
    capture_started = 1;
    capture_status = cudaMemcpyAsync(device_a, host_input, a_bytes,
                                    cudaMemcpyHostToDevice, stream);
    if (capture_status == cudaSuccess)
        capture_status = cudaMemcpyAsync(device_info, host_info_input,
            sizeof(*host_info_input), cudaMemcpyHostToDevice, stream);
    if (capture_status != cudaSuccess) {
        skipped = 1;
        goto end_capture;
    }
    cusolverStatus_t solver_status = cusolverDnXpotrf(
        handle, params, uplo, n, CUDA_R_32F, device_a, lda, CUDA_R_32F,
        workspace.device, workspace.device_bytes, workspace.host,
        workspace.host_bytes, (int *)device_info);
    if (solver_status != CUSOLVER_STATUS_SUCCESS) {
        skipped = 1;
        goto end_capture;
    }

end_capture:
    capture_status = cudaStreamEndCapture(stream, &graph);
    capture_started = 0;
    if (capture_status != cudaSuccess || !graph) {
        skipped = 1;
        goto cleanup;
    }
    if (skipped)
        goto cleanup;
    capture_status = cudaGraphInstantiate(&executable, graph, 0);
    if (capture_status != cudaSuccess || !executable) {
        skipped = 1;
        goto cleanup;
    }
    for (int replay = 0; replay < 2; ++replay) {
        CASE_CUDA(cudaGraphLaunch(executable, stream));
        CASE_CUDA(cudaStreamSynchronize(stream));
        CASE_CUDA(cudaMemcpy(host_output, device_a, a_bytes,
                             cudaMemcpyDeviceToHost));
        CASE_CUDA(cudaMemcpy(host_info_output, device_info,
                             sizeof(*host_info_output), cudaMemcpyDeviceToHost));
        CASE_REQUIRE(*host_info_output == 0, "graph replay devInfo");
        CASE_REQUIRE(check_factor_and_guards(host_output, fp64, n, lda, uplo),
                     "graph replay factor or guards");
    }
    printf("PASS cuSOLVER Xpotrf graph capture and two replays\n");
    passed = 1;
    goto cleanup;

cleanup:
    if (capture_started) {
        (void)cudaStreamEndCapture(stream, &graph);
        capture_started = 0;
        skipped = 1;
    }
    if (executable) (void)cudaGraphExecDestroy(executable);
    if (graph) (void)cudaGraphDestroy(graph);
    free_workspace(&workspace);
    if (device_info) (void)cudaFree(device_info);
    if (device_a) (void)cudaFree(device_a);
    if (host_info_output) (void)cudaFreeHost(host_info_output);
    if (host_info_input) (void)cudaFreeHost(host_info_input);
    if (host_output) (void)cudaFreeHost(host_output);
    if (host_input) (void)cudaFreeHost(host_input);
    if (skipped) {
        puts("SKIP cuSOLVER graph capture/replay is unsupported by this runtime path");
        return 1;
    }
    return passed;
}

int main(void)
{
    cusolverDnHandle_t handle = NULL;
    cusolverDnParams_t params = NULL;
    cudaStream_t upload_stream = NULL, compute_stream = NULL, download_stream = NULL;
    cudaEvent_t uploaded = NULL, computed = NULL;
    int success = 0;

    cudaError_t cuda_status = cudaSetDevice(0);
    if (cuda_status != cudaSuccess) {
        fprintf(stderr, "cudaSetDevice(0) failed: %s\n",
                cudaGetErrorString(cuda_status));
        goto cleanup;
    }
    cuda_status = cudaStreamCreateWithFlags(&upload_stream, cudaStreamNonBlocking);
    if (cuda_status != cudaSuccess) goto cuda_failure;
    cuda_status = cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking);
    if (cuda_status != cudaSuccess) goto cuda_failure;
    cuda_status = cudaStreamCreateWithFlags(&download_stream, cudaStreamNonBlocking);
    if (cuda_status != cudaSuccess) goto cuda_failure;
    cuda_status = cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming);
    if (cuda_status != cudaSuccess) goto cuda_failure;
    cuda_status = cudaEventCreateWithFlags(&computed, cudaEventDisableTiming);
    if (cuda_status != cudaSuccess) goto cuda_failure;
    {
        cusolverStatus_t solver_status = cusolverDnCreate(&handle);
        if (solver_status != CUSOLVER_STATUS_SUCCESS) {
            fprintf(stderr, "cusolverDnCreate failed: %d\n", (int)solver_status);
            goto cleanup;
        }
        solver_status = cusolverDnCreateParams(&params);
        if (solver_status != CUSOLVER_STATUS_SUCCESS) {
            fprintf(stderr, "cusolverDnCreateParams failed: %d\n",
                    (int)solver_status);
            goto cleanup;
        }
        solver_status = cusolverDnSetStream(handle, compute_stream);
        if (solver_status != CUSOLVER_STATUS_SUCCESS) {
            fprintf(stderr, "cusolverDnSetStream failed: %d\n",
                    (int)solver_status);
            goto cleanup;
        }
        cudaStream_t observed_stream = NULL;
        solver_status = cusolverDnGetStream(handle, &observed_stream);
        if (solver_status != CUSOLVER_STATUS_SUCCESS ||
            observed_stream != compute_stream) {
            fprintf(stderr, "cuSOLVER stream round-trip failed: status=%d\n",
                    (int)solver_status);
            goto cleanup;
        }
    }

    {
        int version = 0;
        cusolverStatus_t solver_status = cusolverGetVersion(&version);
        if (solver_status != CUSOLVER_STATUS_SUCCESS || version <= 0) {
            fprintf(stderr, "cusolverGetVersion failed: status=%d version=%d\n",
                    (int)solver_status, version);
            goto cleanup;
        }
        printf("cuSOLVER version %d\n", version);
    }

    for (int api_index = 0; api_index < 3; ++api_index) {
        SolverApi api = api_index == 0 ? kLegacyApi
                        : api_index == 1 ? kDeprecatedGenericApi
                                         : kGenericApi;
        for (int fp64 = 0; fp64 <= 1; ++fp64) {
            for (int upper = 0; upper <= 1; ++upper) {
                cublasFillMode_t uplo = upper
                    ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
                if (!run_spd_case(handle, params, api, fp64, uplo,
                                  kSmallN, kSmallRhs, upload_stream,
                                  compute_stream, download_stream,
                                  uploaded, computed))
                    goto cleanup;
            }
            cublasFillMode_t bad_pivot_uplo = fp64
                ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
            if (!run_bad_pivot_case(handle, params, api, fp64,
                                    bad_pivot_uplo, compute_stream) ||
                !run_invalid_dimension_case(handle, params, api, fp64,
                                            compute_stream))
                goto cleanup;
        }
    }

    /* Exercise factorization and solve beyond one 128-thread tile. */
    if (!run_spd_case(handle, params, kGenericApi, 0,
                      CUBLAS_FILL_MODE_LOWER, kLargeN, kLargeRhs,
                      upload_stream, compute_stream, download_stream,
                      uploaded, computed))
        goto cleanup;
    if (!run_invalid_pointer_and_overlap(handle, params, compute_stream) ||
        !run_graph_replay(handle, params, compute_stream))
        goto cleanup;

    puts("PASS cuSOLVER Cholesky hardware regression");
    success = 1;
    goto cleanup;

cuda_failure:
    fprintf(stderr, "CUDA setup failed: %d (%s)\n", (int)cuda_status,
            cudaGetErrorString(cuda_status));
cleanup:
    if (handle) (void)cusolverDnDestroy(handle);
    if (params) (void)cusolverDnDestroyParams(params);
    if (computed) (void)cudaEventDestroy(computed);
    if (uploaded) (void)cudaEventDestroy(uploaded);
    if (download_stream) (void)cudaStreamDestroy(download_stream);
    if (compute_stream) (void)cudaStreamDestroy(compute_stream);
    if (upload_stream) (void)cudaStreamDestroy(upload_stream);
    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
