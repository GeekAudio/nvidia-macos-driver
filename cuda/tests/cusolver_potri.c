#include <cusolverDn.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kN = 5, kLda = kN + 2, kGuard = 2, kInfoSentinel = 0x51515151 };
static const double kGuardValue = -819.5;

#define REQUIRE(condition, message)                                           \
    do {                                                                       \
        if (!(condition)) {                                                    \
            fprintf(stderr, "FAIL %s at line %d: %s\n", label, __LINE__,    \
                    message);                                                  \
            goto cleanup;                                                      \
        }                                                                      \
    } while (0)

#define CUDA_CALL(call)                                                        \
    do {                                                                       \
        cudaError_t status_ = (call);                                          \
        if (status_ != cudaSuccess) {                                          \
            fprintf(stderr, "FAIL %s at line %d: %s -> CUDA %d (%s)\n",      \
                    label, __LINE__, #call, (int)status_,                     \
                    cudaGetErrorString(status_));                              \
            goto cleanup;                                                      \
        }                                                                      \
    } while (0)

#define SOLVER_CALL(call)                                                      \
    do {                                                                       \
        cusolverStatus_t status_ = (call);                                     \
        if (status_ != CUSOLVER_STATUS_SUCCESS) {                              \
            fprintf(stderr, "FAIL %s at line %d: %s -> cuSOLVER %d\n",      \
                    label, __LINE__, #call, (int)status_);                    \
            goto cleanup;                                                      \
        }                                                                      \
    } while (0)

static size_t scalar_size(int fp64)
{
    return fp64 ? sizeof(double) : sizeof(float);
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

/* Fixed signed fixture: A = M^T*M + (kN+1)*I. */
static double fixture_value(int row, int column)
{
    double value = row == column ? kN + 1.0 : 0.0;
    for (int inner = 0; inner < kN; ++inner) {
        const int lhs = (row * 7 + inner * 11 + row * inner * 3) % 13 - 6;
        const int rhs = (column * 7 + inner * 11 + column * inner * 3) % 13 - 6;
        value += (double)(lhs * rhs) / 49.0;
    }
    return value;
}

static void invert_fixture(double inverse[kN * kN])
{
    double augmented[kN][2 * kN];
    for (int row = 0; row < kN; ++row) {
        for (int column = 0; column < kN; ++column) {
            augmented[row][column] = fixture_value(row, column);
            augmented[row][kN + column] = row == column ? 1.0 : 0.0;
        }
    }
    for (int pivot = 0; pivot < kN; ++pivot) {
        int best = pivot;
        for (int row = pivot + 1; row < kN; ++row) {
            if (fabs(augmented[row][pivot]) > fabs(augmented[best][pivot]))
                best = row;
        }
        if (best != pivot) {
            for (int column = 0; column < 2 * kN; ++column) {
                const double temp = augmented[pivot][column];
                augmented[pivot][column] = augmented[best][column];
                augmented[best][column] = temp;
            }
        }
        const double diagonal = augmented[pivot][pivot];
        for (int column = 0; column < 2 * kN; ++column)
            augmented[pivot][column] /= diagonal;
        for (int row = 0; row < kN; ++row) {
            if (row == pivot)
                continue;
            const double multiplier = augmented[row][pivot];
            for (int column = 0; column < 2 * kN; ++column)
                augmented[row][column] -= multiplier * augmented[pivot][column];
        }
    }
    for (int row = 0; row < kN; ++row)
        for (int column = 0; column < kN; ++column)
            inverse[(size_t)row + (size_t)column * kN] =
                augmented[row][kN + column];
}

static void fill_fixture(void *matrix, int fp64, cublasFillMode_t uplo)
{
    const size_t elements = 2u * kGuard + (size_t)kLda * kN;
    for (size_t index = 0; index < elements; ++index)
        scalar_store(matrix, fp64, index, kGuardValue);
    for (int column = 0; column < kN; ++column) {
        for (int row = 0; row < kN; ++row) {
            const int selected = uplo == CUBLAS_FILL_MODE_LOWER
                ? row >= column : row <= column;
            if (selected)
                scalar_store(matrix, fp64, kGuard + (size_t)row +
                    (size_t)column * kLda, fixture_value(row, column));
        }
    }
}

static void fill_singular_factor(void *matrix, int fp64, cublasFillMode_t uplo)
{
    const size_t elements = 2u * kGuard + (size_t)kLda * kN;
    for (size_t index = 0; index < elements; ++index)
        scalar_store(matrix, fp64, index, kGuardValue);
    for (int column = 0; column < kN; ++column) {
        for (int row = 0; row < kN; ++row) {
            const int selected = uplo == CUBLAS_FILL_MODE_LOWER
                ? row >= column : row <= column;
            if (selected) {
                const double value = row == column
                    ? (row == 2 ? 0.0 : row + 1.0)
                    : ((row + column) % 2 ? -0.125 : 0.25);
                scalar_store(matrix, fp64, kGuard + (size_t)row +
                    (size_t)column * kLda, value);
            }
        }
    }
}

static cusolverStatus_t call_potrf(cusolverDnHandle_t handle, int fp64,
                                   cublasFillMode_t uplo, void *a, int *info)
{
    if (fp64)
        return cusolverDnDpotrf(handle, uplo, kN, a, kLda, NULL, 0, info);
    return cusolverDnSpotrf(handle, uplo, kN, a, kLda, NULL, 0, info);
}

static cusolverStatus_t query_potri(cusolverDnHandle_t handle, int fp64,
                                    cublasFillMode_t uplo, int n, void *a,
                                    int lda,
                                    int *lwork)
{
    if (fp64)
        return cusolverDnDpotri_bufferSize(handle, uplo, n, a, lda, lwork);
    return cusolverDnSpotri_bufferSize(handle, uplo, n, a, lda, lwork);
}

static cusolverStatus_t call_potri(cusolverDnHandle_t handle, int fp64,
                                   cublasFillMode_t uplo, int n, void *a,
                                   void *workspace, int lwork, int *info)
{
    if (fp64)
        return cusolverDnDpotri(handle, uplo, n, a, kLda,
                                workspace, lwork, info);
    return cusolverDnSpotri(handle, uplo, n, a, kLda,
                            workspace, lwork, info);
}

static int check_case(cusolverDnHandle_t handle, cudaStream_t stream,
                      int fp64, cublasFillMode_t uplo)
{
    const char *precision = fp64 ? "Dpotri" : "Spotri";
    char label[80];
    (void)snprintf(label, sizeof(label), "%s uplo=%d", precision, (int)uplo);
    const size_t width = scalar_size(fp64);
    const size_t matrix_elements = 2u * kGuard + (size_t)kLda * kN;
    const size_t matrix_bytes = matrix_elements * width;
    const size_t work_elements = (size_t)kN * kN;
    const size_t work_bytes = work_elements * width;
    double expected[kN * kN];
    void *host_matrix = malloc(matrix_bytes);
    void *host_factor = malloc(matrix_bytes);
    void *host_singular = malloc(matrix_bytes);
    void *device_matrix = NULL;
    void *device_workspace = NULL;
    int *device_info = NULL;
    int info = kInfoSentinel;
    int lwork = -1;
    int passed = 0;

    if (!host_matrix || !host_factor || !host_singular) {
        fprintf(stderr, "FAIL %s host allocation failed\n", label);
        goto cleanup;
    }
    fill_fixture(host_matrix, fp64, uplo);
    invert_fixture(expected);
    CUDA_CALL(cudaMalloc(&device_matrix, matrix_bytes));
    CUDA_CALL(cudaMalloc(&device_workspace, work_bytes));
    CUDA_CALL(cudaMalloc((void **)&device_info, sizeof(*device_info)));
    CUDA_CALL(cudaMemcpy(device_matrix, host_matrix, matrix_bytes,
                         cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemset(device_info, 0x51, sizeof(*device_info)));
    CUDA_CALL(cudaStreamSynchronize(NULL));

    void *a = (char *)device_matrix + kGuard * width;
    SOLVER_CALL(call_potrf(handle, fp64, uplo, a, device_info));
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    REQUIRE(info == 0, "POTRF fixture did not produce a valid factor");

    SOLVER_CALL(query_potri(handle, fp64, uplo, kN, a, kLda, &lwork));
    REQUIRE(lwork == (int)work_elements,
            "POTRI workspace query must return n*n elements");
    SOLVER_CALL(call_potri(handle, fp64, uplo, kN, a, device_workspace,
                           lwork, device_info));
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(host_matrix, device_matrix, matrix_bytes,
                         cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    REQUIRE(info == 0, "POTRI did not write info=0");

    const double tolerance = fp64 ? 3.0e-11 : 1.2e-4;
    double max_error = 0.0;
    for (int column = 0; column < kN; ++column) {
        for (int row = 0; row < kN; ++row) {
            const size_t index = kGuard + (size_t)row +
                                 (size_t)column * kLda;
            const int selected = uplo == CUBLAS_FILL_MODE_LOWER
                ? row >= column : row <= column;
            const double actual = scalar_load(host_matrix, fp64, index);
            if (selected) {
                const double error = fabs(actual -
                    expected[(size_t)row + (size_t)column * kN]);
                if (error > max_error)
                    max_error = error;
            } else {
                REQUIRE(actual == kGuardValue,
                        "POTRI changed the unselected triangle");
            }
        }
    }
    REQUIRE(max_error <= tolerance,
            "POTRI result differs from CPU inverse of the fixture");
    for (size_t index = 0; index < matrix_elements; ++index) {
        const size_t relative = index < kGuard ? SIZE_MAX : index - kGuard;
        const size_t column = relative == SIZE_MAX
            ? SIZE_MAX : relative / (size_t)kLda;
        const size_t row = relative == SIZE_MAX
            ? SIZE_MAX : relative % (size_t)kLda;
        if (column >= kN || row >= kN)
            REQUIRE(scalar_load(host_matrix, fp64, index) == kGuardValue,
                    "POTRI changed outer guards or lda padding");
    }
    memcpy(host_factor, host_matrix, matrix_bytes);

    REQUIRE(call_potri(handle, fp64, uplo, kN, a, device_workspace,
                       -1, device_info) == CUSOLVER_STATUS_INVALID_VALUE,
            "short lwork should return INVALID_VALUE");
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    if (info != -6)
        fprintf(stderr, "FAIL %s short lwork wrote devInfo=%d, expected -6\n",
                label, info);
    REQUIRE(info == -6, "short lwork should write devInfo=-6");
    CUDA_CALL(cudaMemcpy(host_matrix, device_matrix, matrix_bytes,
                         cudaMemcpyDeviceToHost));
    REQUIRE(memcmp(host_matrix, host_factor, matrix_bytes) == 0,
            "short lwork validation changed the matrix");

    fill_singular_factor(host_singular, fp64, uplo);
    CUDA_CALL(cudaMemcpy(device_matrix, host_singular, matrix_bytes,
                         cudaMemcpyHostToDevice));
    CUDA_CALL(cudaMemset(device_info, 0x51, sizeof(*device_info)));
    CUDA_CALL(cudaStreamSynchronize(NULL));
    SOLVER_CALL(call_potri(handle, fp64, uplo, kN, a, device_workspace,
                           lwork, device_info));
    CUDA_CALL(cudaStreamSynchronize(stream));
    CUDA_CALL(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    REQUIRE(info == 3, "zero factor diagonal should write info=3");
    CUDA_CALL(cudaMemcpy(host_matrix, device_matrix, matrix_bytes,
                         cudaMemcpyDeviceToHost));
    REQUIRE(memcmp(host_matrix, host_singular, matrix_bytes) == 0,
            "singular-factor path changed the matrix");

    printf("PASS %s workspace=%zu max-error=%.3e info=0/-6/3\n",
           label, work_elements, max_error);
    passed = 1;

cleanup:
    if (device_info)
        (void)cudaFree(device_info);
    if (device_workspace)
        (void)cudaFree(device_workspace);
    if (device_matrix)
        (void)cudaFree(device_matrix);
    free(host_singular);
    free(host_factor);
    free(host_matrix);
    return passed;
}

static int check_empty(cusolverDnHandle_t handle, cudaStream_t stream,
                       int fp64, cublasFillMode_t uplo)
{
    const char *label = "potri empty";
    int *device_info = NULL;
    int lwork = -1;
    int info = kInfoSentinel;
    int passed = 0;

    if (cudaMalloc((void **)&device_info, sizeof(*device_info)) != cudaSuccess) {
        fprintf(stderr, "FAIL %s info allocation failed\n", label);
        goto cleanup;
    }
    if (cudaMemset(device_info, 0x51, sizeof(*device_info)) != cudaSuccess ||
        cudaStreamSynchronize(NULL) != cudaSuccess) {
        fprintf(stderr, "FAIL %s info initialization failed\n", label);
        goto cleanup;
    }
    if (query_potri(handle, fp64, uplo, 0, NULL, 1, &lwork) !=
        CUSOLVER_STATUS_SUCCESS || lwork != 0) {
        fprintf(stderr, "FAIL %s empty workspace query\n", label);
        goto cleanup;
    }
    if (call_potri(handle, fp64, uplo, 0, NULL, NULL, 0,
                   device_info) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL %s empty POTRI call\n", label);
        goto cleanup;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess ||
        cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost) !=
            cudaSuccess || info != 0) {
        fprintf(stderr, "FAIL %s empty POTRI wrote devInfo=%d\n", label, info);
        goto cleanup;
    }
    passed = 1;

cleanup:
    if (device_info)
        (void)cudaFree(device_info);
    return passed;
}

int main(void)
{
    const char *label = "cusolver_potri";
    cudaStream_t stream = NULL;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        fprintf(stderr, "FAIL %s nonblocking stream creation failed\n", label);
        return 1;
    }
    cusolverDnHandle_t handle = NULL;
    if (cusolverDnCreate(&handle) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL %s handle creation failed\n", label);
        (void)cudaStreamDestroy(stream);
        return 1;
    }
    if (cusolverDnSetStream(handle, stream) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL %s stream assignment failed\n", label);
        (void)cusolverDnDestroy(handle);
        (void)cudaStreamDestroy(stream);
        return 1;
    }

    int passed = 1;
    for (int fp64 = 0; fp64 <= 1; ++fp64) {
        for (int uplo = CUBLAS_FILL_MODE_LOWER;
             uplo <= CUBLAS_FILL_MODE_UPPER; ++uplo) {
            passed &= check_case(handle, stream, fp64,
                                 (cublasFillMode_t)uplo);
            passed &= check_empty(handle, stream, fp64,
                                  (cublasFillMode_t)uplo);
        }
    }
    if (cusolverDnDestroy(handle) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL %s handle destruction failed\n", label);
        (void)cudaStreamDestroy(stream);
        return 1;
    }
    if (cudaStreamDestroy(stream) != cudaSuccess) {
        fprintf(stderr, "FAIL %s stream destruction failed\n", label);
        return 1;
    }
    return passed ? 0 : 1;
}
