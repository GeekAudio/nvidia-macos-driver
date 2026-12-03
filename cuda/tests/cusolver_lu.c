#include <cusolverDn.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    kSmall = 6,
    kRhs = 131,
    kInfoSentinel = 0x5a5a5a5a
};

static const double kMatrixGuard = 31415.125;
static const double kRhsGuard = -27182.625;

typedef enum ApiKind {
    kTypedApi,
    kDeprecatedApi,
    kGenericApi
} ApiKind;

typedef struct Workspace {
    int legacy_elements;
    size_t device_bytes;
    size_t host_bytes;
    void *device;
    void *host;
} Workspace;

#define REQUIRE(condition, message)                                           \
    do {                                                                       \
        if (!(condition)) {                                                    \
            fprintf(stderr, "FAIL %s at line %d: %s\n", label, __LINE__,    \
                    message);                                                 \
            goto cleanup;                                                     \
        }                                                                      \
    } while (0)

#define CUDA_CALL(call)                                                       \
    do {                                                                       \
        cudaError_t status_ = (call);                                          \
        if (status_ != cudaSuccess) {                                          \
            fprintf(stderr, "FAIL %s at line %d: %s -> CUDA %d (%s)\n",      \
                    label, __LINE__, #call, (int)status_,                     \
                    cudaGetErrorString(status_));                             \
            goto cleanup;                                                     \
        }                                                                      \
    } while (0)

#define SOLVER_CALL(call)                                                     \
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

static const char *api_name(ApiKind api)
{
    switch (api) {
    case kTypedApi: return "typed";
    case kDeprecatedApi: return "deprecated";
    case kGenericApi: return "X";
    }
    return "unknown";
}

static void scalar_store(void *data, int fp64, size_t index, double value)
{
    if (fp64)
        ((double *)data)[index] = value;
    else
        ((float *)data)[index] = (float)value;
}

static double scalar_load(const void *data, int fp64, size_t index)
{
    return fp64 ? ((const double *)data)[index] : ((const float *)data)[index];
}

static int close_enough(double actual, double expected, int fp64)
{
    const double tolerance = fp64 ? 2e-11 : 3e-4;
    return isfinite(actual) &&
           fabs(actual - expected) <= tolerance * fmax(1.0, fabs(expected));
}

static double original_value(int row, int column, int rows, int pivoted)
{
    static const int row_order[] = {3, 0, 5, 2, 1, 4, 6, 7};
    const int source = pivoted
        ? (rows > (int)(sizeof(row_order) / sizeof(row_order[0]))
            ? rows - row - 1 : row_order[row])
        : row;
    if (column < rows) {
        if (source == column)
            return 12.0 + source;
        return 0.125 * ((source * 7 + column * 5) % 9 - 4);
    }
    return 0.0625 * ((source * 11 + column * 3) % 7 - 3);
}

static void fill_input(void *data, int fp64, int rows, int columns, int lda,
                       int pivoted)
{
    for (int column = 0; column < columns; ++column) {
        for (int row = 0; row < lda; ++row) {
            const size_t index = (size_t)column * lda + row;
            const double value = row < rows
                ? original_value(row, column, rows, pivoted) : kMatrixGuard;
            scalar_store(data, fp64, index, value);
        }
    }
}

static double solution_value(int row, int rhs)
{
    return ((row * 13 + rhs * 7) % 17 - 8) / 5.0;
}

static void fill_rhs(void *data, int fp64, const void *a, int n, int lda,
                     int ldb, int nrhs, cublasOperation_t trans)
{
    for (int rhs = 0; rhs < nrhs; ++rhs) {
        for (int row = 0; row < ldb; ++row) {
            const size_t index = (size_t)rhs * ldb + row;
            if (row >= n) {
                scalar_store(data, fp64, index, kRhsGuard);
                continue;
            }
            double value = 0.0;
            for (int column = 0; column < n; ++column) {
                const size_t a_index = trans == CUBLAS_OP_N
                    ? (size_t)row + (size_t)column * lda
                    : (size_t)column + (size_t)row * lda;
                value += scalar_load(a, fp64, a_index) *
                         solution_value(column, rhs);
            }
            scalar_store(data, fp64, index, value);
        }
    }
}

static int reference_getrf(double *matrix, int rows, int columns, int lda,
                           int *pivots, int pivoting)
{
    const int steps = rows < columns ? rows : columns;
    for (int k = 0; k < steps; ++k) {
        int pivot = k;
        if (pivoting) {
            for (int row = k + 1; row < rows; ++row) {
                const double current = fabs(matrix[(size_t)row + (size_t)k * lda]);
                const double best = fabs(matrix[(size_t)pivot + (size_t)k * lda]);
                if (current > best)
                    pivot = row;
            }
        }
        pivots[k] = pivot + 1;
        if (matrix[(size_t)pivot + (size_t)k * lda] == 0.0)
            return k + 1;
        if (pivot != k) {
            for (int column = 0; column < columns; ++column) {
                double *left = &matrix[(size_t)k + (size_t)column * lda];
                double *right = &matrix[(size_t)pivot + (size_t)column * lda];
                const double temporary = *left;
                *left = *right;
                *right = temporary;
            }
        }
        const double diagonal = matrix[(size_t)k + (size_t)k * lda];
        for (int row = k + 1; row < rows; ++row)
            matrix[(size_t)row + (size_t)k * lda] /= diagonal;
        for (int column = k + 1; column < columns; ++column) {
            for (int row = k + 1; row < rows; ++row) {
                matrix[(size_t)row + (size_t)column * lda] -=
                    matrix[(size_t)row + (size_t)k * lda] *
                    matrix[(size_t)k + (size_t)column * lda];
            }
        }
    }
    return 0;
}

static int check_factorization(const void *gpu_matrix, int fp64,
                               const void *original, int rows, int columns,
                               int lda, const int *expected_pivots,
                               const void *gpu_pivots, int pivot64,
                               int pivoting)
{
    const int steps = rows < columns ? rows : columns;
    double *permuted = calloc((size_t)rows * columns, sizeof(*permuted));
    if (!permuted)
        return 0;
    for (int column = 0; column < columns; ++column)
        for (int row = 0; row < rows; ++row)
            permuted[(size_t)row + (size_t)column * rows] =
                scalar_load(original, fp64, (size_t)row + (size_t)column * lda);

    for (int k = 0; k < steps; ++k) {
        const int pivot = pivoting ? expected_pivots[k] - 1 : k;
        if (pivoting) {
            const int64_t observed = pivot64
                ? ((const int64_t *)gpu_pivots)[k]
                : ((const int32_t *)gpu_pivots)[k];
            if (observed != expected_pivots[k]) {
                free(permuted);
                return 0;
            }
        }
        if (pivot != k) {
            for (int column = 0; column < columns; ++column) {
                double *left = &permuted[(size_t)k + (size_t)column * rows];
                double *right = &permuted[(size_t)pivot + (size_t)column * rows];
                const double temporary = *left;
                *left = *right;
                *right = temporary;
            }
        }
    }

    int valid = 1;
    for (int column = 0; column < columns && valid; ++column) {
        for (int row = 0; row < rows; ++row) {
            double product = 0.0;
            const int end = row < column ? row : column;
            for (int k = 0; k <= end && k < steps; ++k) {
                const double lower = row == k ? 1.0 :
                    scalar_load(gpu_matrix, fp64, (size_t)row + (size_t)k * lda);
                const double upper = scalar_load(gpu_matrix, fp64,
                    (size_t)k + (size_t)column * lda);
                product += lower * upper;
            }
            if (!close_enough(product, permuted[(size_t)row + (size_t)column * rows],
                              fp64)) {
                valid = 0;
                break;
            }
        }
    }

    for (int column = 0; column < columns && valid; ++column) {
        for (int row = rows; row < lda; ++row) {
            if (scalar_load(gpu_matrix, fp64, (size_t)row + (size_t)column * lda)
                != kMatrixGuard) {
                valid = 0;
                break;
            }
        }
    }
    free(permuted);
    return valid;
}

static cusolverStatus_t query_workspace(ApiKind api, cusolverDnHandle_t handle,
                                       cusolverDnParams_t params, int fp64,
                                       int rows, int columns, void *device_a,
                                       int lda, Workspace *workspace)
{
    if (api == kTypedApi) {
        if (fp64)
            return cusolverDnDgetrf_bufferSize(handle, rows, columns,
                (double *)device_a, lda, &workspace->legacy_elements);
        return cusolverDnSgetrf_bufferSize(handle, rows, columns,
            (float *)device_a, lda, &workspace->legacy_elements);
    }
    size_t device_bytes = 0;
    size_t host_bytes = 0;
    cusolverStatus_t status;
    if (api == kDeprecatedApi) {
        status = cusolverDnGetrf_bufferSize(handle, params, rows, columns,
            scalar_type(fp64), device_a, lda, scalar_type(fp64), &device_bytes);
    } else {
        status = cusolverDnXgetrf_bufferSize(handle, params, rows, columns,
            scalar_type(fp64), device_a, lda, scalar_type(fp64),
            &device_bytes, &host_bytes);
    }
    if (status == CUSOLVER_STATUS_SUCCESS) {
        workspace->device_bytes = device_bytes;
        workspace->host_bytes = host_bytes;
    }
    return status;
}

static cusolverStatus_t call_getrf(ApiKind api, cusolverDnHandle_t handle,
                                   cusolverDnParams_t params, int fp64,
                                   int rows, int columns, void *device_a,
                                   int lda, Workspace *workspace,
                                   void *device_pivots, int pivoting,
                                   int *device_info)
{
    if (api == kTypedApi) {
        const int *pivots = pivoting ? (const int *)device_pivots : NULL;
        if (fp64)
            return cusolverDnDgetrf(handle, rows, columns, device_a, lda,
                workspace->device, (int *)pivots, device_info);
        return cusolverDnSgetrf(handle, rows, columns, device_a, lda,
            workspace->device, (int *)pivots, device_info);
    }
    int64_t *pivots = pivoting ? (int64_t *)device_pivots : NULL;
    if (api == kDeprecatedApi)
        return cusolverDnGetrf(handle, params, rows, columns, scalar_type(fp64),
            device_a, lda, pivots, scalar_type(fp64), workspace->device,
            workspace->device_bytes, device_info);
    return cusolverDnXgetrf(handle, params, rows, columns, scalar_type(fp64),
        device_a, lda, pivots, scalar_type(fp64), workspace->device,
        workspace->device_bytes, workspace->host, workspace->host_bytes,
        device_info);
}

static cusolverStatus_t call_getrs(ApiKind api, cusolverDnHandle_t handle,
                                   cusolverDnParams_t params, int fp64,
                                   cublasOperation_t trans, int n, int nrhs,
                                   const void *device_a, int lda,
                                   const void *device_pivots, int pivoting,
                                   void *device_b, int ldb, int *device_info)
{
    if (api == kTypedApi) {
        const int *pivots = pivoting ? (const int *)device_pivots : NULL;
        if (fp64)
            return cusolverDnDgetrs(handle, trans, n, nrhs, device_a, lda,
                pivots, device_b, ldb, device_info);
        return cusolverDnSgetrs(handle, trans, n, nrhs, device_a, lda,
            pivots, device_b, ldb, device_info);
    }
    const int64_t *pivots = pivoting ? (const int64_t *)device_pivots : NULL;
    if (api == kDeprecatedApi)
        return cusolverDnGetrs(handle, params, trans, n, nrhs,
            scalar_type(fp64), device_a, lda, pivots, scalar_type(fp64),
            device_b, ldb, device_info);
    return cusolverDnXgetrs(handle, params, trans, n, nrhs,
        scalar_type(fp64), device_a, lda, pivots, scalar_type(fp64),
        device_b, ldb, device_info);
}

static int allocate_workspace(Workspace *workspace)
{
    if (workspace->device_bytes) {
        if (cudaMalloc(&workspace->device, workspace->device_bytes) != cudaSuccess)
            return 0;
    }
    if (workspace->host_bytes &&
        cudaMallocHost(&workspace->host, workspace->host_bytes) != cudaSuccess)
        return 0;
    return 1;
}

static int check_solution(const void *gpu_b, int fp64, int n, int ldb,
                          int nrhs)
{
    for (int rhs = 0; rhs < nrhs; ++rhs) {
        for (int row = 0; row < n; ++row) {
            const double actual = scalar_load(gpu_b, fp64,
                (size_t)rhs * ldb + row);
            if (!close_enough(actual, solution_value(row, rhs), fp64))
                return 0;
        }
        for (int row = n; row < ldb; ++row) {
            if (scalar_load(gpu_b, fp64, (size_t)rhs * ldb + row) != kRhsGuard)
                return 0;
        }
    }
    return 1;
}

static int run_case(cusolverDnHandle_t handle, cusolverDnParams_t params,
                    ApiKind api, int fp64, int rows, int columns,
                    cublasOperation_t trans, int no_pivot, int graph,
                    cudaStream_t upload_stream, cudaStream_t compute_stream,
                    cudaStream_t download_stream, cudaEvent_t uploaded,
                    cudaEvent_t completed)
{
    const int square_solve = rows == columns;
    const int nrhs = square_solve ? kRhs : 0;
    const int lda = rows + 2;
    const int ldb = rows + 3;
    const int pivoting = !no_pivot;
    const int pivot64 = api != kTypedApi;
    const int steps = rows < columns ? rows : columns;
    const size_t width = scalar_size(fp64);
    const size_t matrix_bytes = (size_t)lda * columns * width;
    const size_t rhs_bytes = (size_t)ldb * (nrhs ? nrhs : 1) * width;
    const size_t pivot_width = pivot64 ? sizeof(int64_t) : sizeof(int32_t);
    const size_t pivot_bytes = (size_t)steps * pivot_width;
    const char *label = "cuSOLVER LU";
    void *host_a = NULL, *host_b = NULL, *gpu_a = NULL, *gpu_b = NULL;
    void *host_out_a = NULL, *host_out_b = NULL;
    void *host_pivots = NULL, *gpu_pivots = NULL;
    int *host_info = NULL, *gpu_info = NULL;
    double *reference = NULL;
    int *expected_pivots = NULL;
    Workspace workspace = { .legacy_elements = -1 };
    cudaGraph_t graph_object = NULL;
    cudaGraphExec_t executable = NULL;
    int capture_started = 0, passed = 0;

    label = api == kTypedApi ? (fp64 ? "typed Dgetrf" : "typed Sgetrf") :
            api == kDeprecatedApi ? (fp64 ? "deprecated Dgetrf" : "deprecated Sgetrf") :
                                    (fp64 ? "Xgetrf f64" : "Xgetrf f32");
    host_a = calloc(1, matrix_bytes);
    host_b = calloc(1, rhs_bytes);
    host_out_a = calloc(1, matrix_bytes);
    host_out_b = calloc(1, rhs_bytes);
    reference = calloc((size_t)rows * columns, sizeof(*reference));
    expected_pivots = calloc((size_t)steps, sizeof(*expected_pivots));
    host_info = calloc(1, sizeof(*host_info));
    if (pivoting)
        host_pivots = calloc(1, pivot_bytes);
    REQUIRE(host_a && host_b && host_out_a && host_out_b && reference &&
            expected_pivots && host_info && (!pivoting || host_pivots),
            "host allocation failed");

    fill_input(host_a, fp64, rows, columns, lda, pivoting);
    for (int column = 0; column < columns; ++column)
        for (int row = 0; row < rows; ++row)
            reference[(size_t)row + (size_t)column * rows] =
                scalar_load(host_a, fp64, (size_t)row + (size_t)column * lda);
    const int reference_info = reference_getrf(reference, rows, columns,
                                                rows, expected_pivots, pivoting);
    REQUIRE(reference_info == 0, "CPU pivoted LU input is singular");
    if (nrhs)
        fill_rhs(host_b, fp64, host_a, rows, lda, ldb, nrhs, trans);
    *host_info = kInfoSentinel;

    CUDA_CALL(cudaMalloc(&gpu_a, matrix_bytes));
    CUDA_CALL(cudaMalloc(&gpu_b, rhs_bytes));
    CUDA_CALL(cudaMalloc((void **)&gpu_info, sizeof(*gpu_info)));
    if (pivoting)
        CUDA_CALL(cudaMalloc(&gpu_pivots, pivot_bytes));
    SOLVER_CALL(query_workspace(api, handle, params, fp64, rows, columns,
                                gpu_a, lda, &workspace));
    if (api == kTypedApi) {
        REQUIRE(workspace.legacy_elements >= 0,
                "typed GETRF returned a negative workspace length");
        workspace.device_bytes = (size_t)workspace.legacy_elements * width;
    }
    REQUIRE(allocate_workspace(&workspace), "workspace allocation failed");

    if (graph) {
        cudaError_t status = cudaStreamBeginCapture(
            compute_stream, cudaStreamCaptureModeGlobal);
        REQUIRE(status == cudaSuccess, "begin capture failed");
        capture_started = 1;
        cusolverStatus_t solver_status = call_getrf(api, handle, params, fp64,
            rows, columns, gpu_a, lda, &workspace, gpu_pivots,
            pivoting, gpu_info);
        REQUIRE(solver_status == CUSOLVER_STATUS_SUCCESS,
                "GETRF capture failed");
        if (nrhs) {
            solver_status = call_getrs(api, handle, params, fp64, trans, rows,
                nrhs, gpu_a, lda, gpu_pivots, pivoting, gpu_b, ldb, gpu_info);
            REQUIRE(solver_status == CUSOLVER_STATUS_SUCCESS,
                    "GETRS capture failed");
        }
        CUDA_CALL(cudaStreamEndCapture(compute_stream, &graph_object));
        capture_started = 0;
        REQUIRE(graph_object != NULL, "capture returned an empty graph");
        CUDA_CALL(cudaGraphInstantiate(&executable, graph_object, 0));
    }

    for (int repetition = 0; repetition < (graph ? 2 : 1); ++repetition) {
        CUDA_CALL(cudaMemcpyAsync(gpu_a, host_a, matrix_bytes,
            cudaMemcpyHostToDevice, upload_stream));
        CUDA_CALL(cudaMemcpyAsync(gpu_b, host_b, rhs_bytes,
            cudaMemcpyHostToDevice, upload_stream));
        CUDA_CALL(cudaMemcpyAsync(gpu_info, host_info, sizeof(*host_info),
            cudaMemcpyHostToDevice, upload_stream));
        if (pivoting) {
            memset(host_pivots, 0, pivot_bytes);
            CUDA_CALL(cudaMemcpyAsync(gpu_pivots, host_pivots, pivot_bytes,
                cudaMemcpyHostToDevice, upload_stream));
        }
        CUDA_CALL(cudaEventRecord(uploaded, upload_stream));
        CUDA_CALL(cudaStreamWaitEvent(compute_stream, uploaded, 0));

        if (graph) {
            CUDA_CALL(cudaGraphLaunch(executable, compute_stream));
        } else {
            SOLVER_CALL(call_getrf(api, handle, params, fp64, rows, columns,
                gpu_a, lda, &workspace, gpu_pivots, pivoting, gpu_info));
            if (nrhs) {
                SOLVER_CALL(call_getrs(api, handle, params, fp64, trans, rows,
                    nrhs, gpu_a, lda, gpu_pivots, pivoting,
                    gpu_b, ldb, gpu_info));
            }
        }
        CUDA_CALL(cudaEventRecord(completed, compute_stream));
        CUDA_CALL(cudaStreamWaitEvent(download_stream, completed, 0));
        CUDA_CALL(cudaMemcpyAsync(host_out_a, gpu_a, matrix_bytes,
            cudaMemcpyDeviceToHost, download_stream));
        if (nrhs)
            CUDA_CALL(cudaMemcpyAsync(host_out_b, gpu_b, rhs_bytes,
                cudaMemcpyDeviceToHost, download_stream));
        CUDA_CALL(cudaMemcpyAsync(host_info, gpu_info, sizeof(*host_info),
            cudaMemcpyDeviceToHost, download_stream));
        if (pivoting)
            CUDA_CALL(cudaMemcpyAsync(host_pivots, gpu_pivots, pivot_bytes,
                cudaMemcpyDeviceToHost, download_stream));
        CUDA_CALL(cudaStreamSynchronize(download_stream));

        REQUIRE(*host_info == 0, "devInfo reports a successful LU as failed");
        REQUIRE(check_factorization(host_out_a, fp64, host_a, rows, columns,
                    lda, expected_pivots, host_pivots, pivot64, pivoting),
                "PA=LU, pivot sequence, or matrix padding check failed");
        if (nrhs)
            REQUIRE(check_solution(host_out_b, fp64, rows, ldb, nrhs),
                    "GETRS solution or B padding check failed");
    }

    printf("PASS cuSOLVER %s %s %dx%d pivots=%s trans=%d%s\n",
        api_name(api), fp64 ? "FP64" : "FP32", rows, columns,
        pivoting ? "partial" : "none", (int)trans, graph ? " graph×2" : "");
    passed = 1;
    goto cleanup;

cleanup:
    if (capture_started)
        (void)cudaStreamEndCapture(compute_stream, &graph_object);
    if (executable) (void)cudaGraphExecDestroy(executable);
    if (graph_object) (void)cudaGraphDestroy(graph_object);
    if (workspace.device) (void)cudaFree(workspace.device);
    if (workspace.host) (void)cudaFreeHost(workspace.host);
    if (gpu_info) (void)cudaFree(gpu_info);
    if (gpu_pivots) (void)cudaFree(gpu_pivots);
    if (gpu_b) (void)cudaFree(gpu_b);
    if (gpu_a) (void)cudaFree(gpu_a);
    free(host_info);
    free(expected_pivots);
    free(reference);
    free(host_pivots);
    free(host_out_b);
    free(host_out_a);
    free(host_b);
    free(host_a);
    return passed;
}

static int run_singular(cusolverDnHandle_t handle, cusolverDnParams_t params,
                        cudaStream_t stream)
{
    const char *label = "X singular pivot";
    const int n = 3, lda = 4;
    float host_a[12] = {
        0.0f, 0.0f, 0.0f, (float)kMatrixGuard,
        2.0f, 0.0f, 1.0f, (float)kMatrixGuard,
        3.0f, 1.0f, 4.0f, (float)kMatrixGuard
    };
    float *device_a = NULL;
    int64_t *device_pivots = NULL;
    int *device_info = NULL;
    int host_info = kInfoSentinel;
    Workspace workspace = { .legacy_elements = -1 };
    int passed = 0;
    CUDA_CALL(cudaMalloc((void **)&device_a, sizeof(host_a)));
    CUDA_CALL(cudaMalloc((void **)&device_pivots, n * sizeof(*device_pivots)));
    CUDA_CALL(cudaMalloc((void **)&device_info, sizeof(*device_info)));
    CUDA_CALL(cudaMemcpy(device_a, host_a, sizeof(host_a), cudaMemcpyHostToDevice));
    SOLVER_CALL(query_workspace(kGenericApi, handle, params, 0, n, n,
        device_a, lda, &workspace));
    REQUIRE(allocate_workspace(&workspace), "workspace allocation failed");
    SOLVER_CALL(call_getrf(kGenericApi, handle, params, 0, n, n, device_a,
        lda, &workspace, device_pivots, 1, device_info));
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(&host_info, device_info, sizeof(host_info),
                         cudaMemcpyDeviceToHost));
    REQUIRE(host_info == 1, "zero first pivot must return devInfo=1");
    puts("PASS cuSOLVER Xgetrf singular first pivot devInfo=1");
    passed = 1;
cleanup:
    if (workspace.device) (void)cudaFree(workspace.device);
    if (workspace.host) (void)cudaFreeHost(workspace.host);
    if (device_info) (void)cudaFree(device_info);
    if (device_pivots) (void)cudaFree(device_pivots);
    if (device_a) (void)cudaFree(device_a);
    return passed;
}

static int run_bad_pivot(cusolverDnHandle_t handle, cusolverDnParams_t params,
                         ApiKind api, cudaStream_t stream)
{
    const char *label = api == kTypedApi ? "typed invalid GETRS pivot" :
                                          "X invalid GETRS pivot";
    const int n = kSmall, nrhs = kRhs, lda = kSmall + 2, ldb = kSmall + 3;
    const size_t matrix_bytes = (size_t)lda * n * sizeof(float);
    const size_t rhs_bytes = (size_t)ldb * nrhs * sizeof(float);
    const size_t pivot_width = api == kTypedApi ? sizeof(int32_t) : sizeof(int64_t);
    const size_t pivot_bytes = (size_t)n * pivot_width;
    void *host_a = NULL, *host_b = NULL, *host_b_expected = NULL;
    void *device_a = NULL, *device_b = NULL, *device_pivots = NULL;
    int *device_info = NULL;
    int host_info = kInfoSentinel;
    Workspace workspace = { .legacy_elements = -1 };
    int passed = 0;

    host_a = calloc(1, matrix_bytes);
    host_b = calloc(1, rhs_bytes);
    host_b_expected = calloc(1, rhs_bytes);
    REQUIRE(host_a && host_b && host_b_expected, "host allocation failed");
    fill_input(host_a, 0, n, n, lda, 1);
    for (int rhs = 0; rhs < nrhs; ++rhs)
        for (int row = 0; row < n; ++row)
            scalar_store(host_b, 0, (size_t)rhs * ldb + row,
                         -900.0 - rhs * n - row);
    memcpy(host_b_expected, host_b, rhs_bytes);

    CUDA_CALL(cudaMalloc(&device_a, matrix_bytes));
    CUDA_CALL(cudaMalloc(&device_b, rhs_bytes));
    CUDA_CALL(cudaMalloc(&device_pivots, pivot_bytes));
    CUDA_CALL(cudaMalloc((void **)&device_info, sizeof(*device_info)));
    CUDA_CALL(cudaMemcpy(device_a, host_a, matrix_bytes, cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(device_info, &host_info, sizeof(host_info),
                         cudaMemcpyHostToDevice));
    SOLVER_CALL(query_workspace(api, handle, params, 0, n, n,
                                device_a, lda, &workspace));
    if (api == kTypedApi) {
        REQUIRE(workspace.legacy_elements >= 0,
                "typed GETRF returned a negative workspace length");
        workspace.device_bytes = (size_t)workspace.legacy_elements * sizeof(float);
    }
    REQUIRE(allocate_workspace(&workspace), "workspace allocation failed");
    SOLVER_CALL(call_getrf(api, handle, params, 0, n, n, device_a, lda,
        &workspace, device_pivots, 1, device_info));
    CUDA_CALL(cudaStreamSynchronize(stream));

    int32_t pivots32[kSmall];
    int64_t pivots64[kSmall];
    if (api == kTypedApi) {
        for (int i = 0; i < n; ++i)
            pivots32[i] = i + 1;
        pivots32[0] = 0;
        CUDA_CALL(cudaMemcpy(device_pivots, pivots32, pivot_bytes,
                             cudaMemcpyHostToDevice));
    } else {
        for (int i = 0; i < n; ++i)
            pivots64[i] = i + 1;
        pivots64[0] = 0;
        CUDA_CALL(cudaMemcpy(device_pivots, pivots64, pivot_bytes,
                             cudaMemcpyHostToDevice));
    }
    CUDA_CALL(cudaMemcpy(device_b, host_b, rhs_bytes, cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemcpy(device_info, &host_info, sizeof(host_info),
                         cudaMemcpyHostToDevice));
    SOLVER_CALL(call_getrs(api, handle, params, 0, CUBLAS_OP_N, n, nrhs,
        device_a, lda, device_pivots, 1, device_b, ldb, device_info));
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(&host_info, device_info, sizeof(host_info),
                         cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(host_b, device_b, rhs_bytes, cudaMemcpyDeviceToHost));
    REQUIRE(host_info == (api == kTypedApi ? -6 : -8),
            "invalid device pivot must report the documented devInfo index");
    REQUIRE(memcmp(host_b, host_b_expected, rhs_bytes) == 0,
            "invalid pivot must be rejected before modifying any RHS");
    printf("PASS cuSOLVER %s invalid pivot devInfo=%d with %d guarded RHS\n",
           api_name(api), host_info, nrhs);
    passed = 1;
cleanup:
    if (workspace.device) (void)cudaFree(workspace.device);
    if (workspace.host) (void)cudaFreeHost(workspace.host);
    if (device_info) (void)cudaFree(device_info);
    if (device_pivots) (void)cudaFree(device_pivots);
    if (device_b) (void)cudaFree(device_b);
    if (device_a) (void)cudaFree(device_a);
    free(host_b_expected);
    free(host_b);
    free(host_a);
    return passed;
}

int main(void)
{
    cusolverDnHandle_t handle = NULL;
    cusolverDnParams_t params = NULL;
    cudaStream_t upload_stream = NULL, compute_stream = NULL, download_stream = NULL;
    cudaEvent_t uploaded = NULL, completed = NULL;
    int passed = 0;

    if (cudaSetDevice(0) != cudaSuccess ||
        cudaStreamCreateWithFlags(&upload_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&download_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&completed, cudaEventDisableTiming) != cudaSuccess ||
        cusolverDnCreate(&handle) != CUSOLVER_STATUS_SUCCESS ||
        cusolverDnCreateParams(&params) != CUSOLVER_STATUS_SUCCESS ||
        cusolverDnSetAdvOptions(params, CUSOLVERDN_GETRF, CUSOLVER_ALG_0) !=
            CUSOLVER_STATUS_SUCCESS ||
        cusolverDnSetStream(handle, compute_stream) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL cuSOLVER LU test setup\n");
        goto cleanup;
    }

    for (int api = kTypedApi; api <= kGenericApi; ++api) {
        for (int fp64 = 0; fp64 <= 1; ++fp64) {
            if (!run_case(handle, params, (ApiKind)api, fp64, 7, 5,
                          CUBLAS_OP_N, 0, 0, upload_stream, compute_stream,
                          download_stream, uploaded, completed) ||
                !run_case(handle, params, (ApiKind)api, fp64, 5, 7,
                          CUBLAS_OP_N, 0, 0, upload_stream, compute_stream,
                          download_stream, uploaded, completed))
                goto cleanup;
            for (int trans = CUBLAS_OP_N; trans <= CUBLAS_OP_C; ++trans) {
                if (!run_case(handle, params, (ApiKind)api, fp64, kSmall,
                              kSmall, (cublasOperation_t)trans, 0,
                              trans == CUBLAS_OP_C && api == kGenericApi && !fp64,
                              upload_stream, compute_stream, download_stream,
                              uploaded, completed))
                    goto cleanup;
            }
        }
    }

    if (!run_case(handle, params, kGenericApi, 1, 137, 137,
                  CUBLAS_OP_N, 0, 0, upload_stream, compute_stream,
                  download_stream, uploaded, completed))
        goto cleanup;

    if (!run_case(handle, params, kGenericApi, 0, kSmall, kSmall,
                  CUBLAS_OP_N, 1, 0, upload_stream, compute_stream,
                  download_stream, uploaded, completed) ||
        !run_bad_pivot(handle, params, kTypedApi, compute_stream) ||
        !run_bad_pivot(handle, params, kGenericApi, compute_stream) ||
        !run_singular(handle, params, compute_stream))
        goto cleanup;
    puts("PASS cuSOLVER LU hardware regression");
    passed = 1;
cleanup:
    if (handle) (void)cusolverDnDestroy(handle);
    if (params) (void)cusolverDnDestroyParams(params);
    if (completed) (void)cudaEventDestroy(completed);
    if (uploaded) (void)cudaEventDestroy(uploaded);
    if (download_stream) (void)cudaStreamDestroy(download_stream);
    if (compute_stream) (void)cudaStreamDestroy(compute_stream);
    if (upload_stream) (void)cudaStreamDestroy(upload_stream);
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
