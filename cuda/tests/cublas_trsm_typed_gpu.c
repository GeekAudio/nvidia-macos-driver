#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include "cublas_trsm_typed_oracle.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kM = 3, kN = 2, kLda = 5, kLdb = 5, kBatch = 2, kGap = 2 };
enum { kTypeS, kTypeD, kTypeC, kTypeZ };

static size_t
trsm_test_element_bytes(int type)
{
    return (type == kTypeD || type == kTypeZ ? sizeof(double) : sizeof(float)) *
           (type == kTypeC || type == kTypeZ ? 2u : 1u);
}

static int
trsm_test_is_double(int type)
{
    return type == kTypeD || type == kTypeZ;
}

static int
trsm_test_is_complex(int type)
{
    return type == kTypeC || type == kTypeZ;
}

static int
check_cuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess)
        return 1;
    fprintf(stderr, "%s failed: %s (%s)\n", operation,
            cudaGetErrorName(status), cudaGetErrorString(status));
    return 0;
}

static int
check_blas(cublasStatus_t status, const char *operation)
{
    if (status == CUBLAS_STATUS_SUCCESS)
        return 1;
    fprintf(stderr, "%s failed: %s (%s)\n", operation,
            cublasGetStatusName(status), cublasGetStatusString(status));
    return 0;
}

static nvk_trsm_test_value
alpha_value(int type, int edge)
{
    nvk_trsm_test_value value = { edge ? 0.0 : 0.75,
                                  edge || !trsm_test_is_complex(type) ? 0.0 : -0.2 };
    return value;
}

static void
fill_case_matrices(void *host_a,
                   void *host_b,
                   int type,
                   int batch_count,
                   int side,
                   int uplo,
                   int trans,
                   int diag,
                   int edge,
                   nvk_trsm_test_value alpha)
{
    const int is_double = trsm_test_is_double(type);
    const int is_complex = trsm_test_is_complex(type);
    const size_t element_bytes = trsm_test_element_bytes(type);
    const size_t a_stride = (size_t)kLda *
        (size_t)(side == CUBLAS_SIDE_LEFT ? kM : kN) + kGap;
    const size_t b_stride = (size_t)kLdb * kN + kGap;
    const int order = side == CUBLAS_SIDE_LEFT ? kM : kN;

    for (int batch = 0; batch < batch_count; ++batch) {
        unsigned char *a = (unsigned char *)host_a +
                           (size_t)batch * a_stride * element_bytes;
        unsigned char *b = (unsigned char *)host_b +
                           (size_t)batch * b_stride * element_bytes;
        const size_t a_count = (size_t)kLda * (size_t)order + kGap;
        const size_t b_count = (size_t)kLdb * kN + kGap;
        for (size_t index = 0; index < a_count; ++index) {
            nvk_trsm_test_value value = { NAN, NAN };
            nvk_trsm_test_store(a, index, is_double, is_complex, value);
        }
        for (size_t index = 0; index < b_count; ++index) {
            const nvk_trsm_test_value guard = { -8193.5, 333.25 };
            nvk_trsm_test_store(b, index, is_double, is_complex, guard);
        }
        if (!edge) {
            for (int column = 0; column < order; ++column) {
                for (int row = 0; row < order; ++row) {
                    const int stored = (uplo == CUBLAS_FILL_MODE_UPPER && row <= column) ||
                                       (uplo == CUBLAS_FILL_MODE_LOWER && row >= column);
                    if (stored) {
                        nvk_trsm_test_value value;
                        if (row == column && diag == CUBLAS_DIAG_UNIT) {
                            value = (nvk_trsm_test_value){ NAN, NAN };
                        } else if (row == column) {
                            value = (nvk_trsm_test_value){
                                1.75 + 0.25 * row,
                                is_complex ? 0.2 * (row + 1) : 0.0
                            };
                        } else {
                            value = (nvk_trsm_test_value){
                                0.07 * (1 + batch + 2 * row - column),
                                is_complex ? 0.025 * (batch + row + column + 1) : 0.0
                            };
                        }
                        nvk_trsm_test_store(a,
                            (size_t)row + (size_t)column * kLda,
                            is_double, is_complex, value);
                    }
                }
            }
            nvk_trsm_test_form_rhs(a, b, batch, kM, kN, kLda, kLdb,
                                   side, uplo, trans, diag,
                                   is_double, is_complex, alpha);
        } else {
            for (int column = 0; column < kN; ++column)
                for (int row = 0; row < kM; ++row)
                    nvk_trsm_test_store(b,
                        (size_t)row + (size_t)column * kLdb,
                        is_double, is_complex,
                        (nvk_trsm_test_value){ 0.5 + row + column, -0.25 });
        }
    }
}

static cublasStatus_t
call_trsm(int type,
          int batched,
          cublasHandle_t handle,
          cublasSideMode_t side,
          cublasFillMode_t uplo,
          cublasOperation_t trans,
          cublasDiagType_t diag,
          const void *alpha,
          void *device_a,
          void *device_b,
          void *device_a_array,
          void *device_b_array)
{
    if (!batched) {
        switch (type) {
        case kTypeS:
            return cublasStrsm_v2(handle, side, uplo, trans, diag,
                                  kM, kN, alpha, (const float *)device_a,
                                  kLda, (float *)device_b, kLdb);
        case kTypeD:
            return cublasDtrsm_v2(handle, side, uplo, trans, diag,
                                  kM, kN, alpha, (const double *)device_a,
                                  kLda, (double *)device_b, kLdb);
        case kTypeC:
            return cublasCtrsm_v2(handle, side, uplo, trans, diag,
                                  kM, kN, alpha, (const cuComplex *)device_a,
                                  kLda, (cuComplex *)device_b, kLdb);
        default:
            return cublasZtrsm_v2(handle, side, uplo, trans, diag,
                                  kM, kN, alpha, (const cuDoubleComplex *)device_a,
                                  kLda, (cuDoubleComplex *)device_b, kLdb);
        }
    }
    switch (type) {
    case kTypeD:
        return cublasDtrsmBatched(handle, side, uplo, trans, diag,
                                  kM, kN, alpha,
                                  (const double *const *)device_a_array, kLda,
                                  (double *const *)device_b_array, kLdb, kBatch);
    case kTypeC:
        return cublasCtrsmBatched(handle, side, uplo, trans, diag,
                                  kM, kN, alpha,
                                  (const cuComplex *const *)device_a_array, kLda,
                                  (cuComplex *const *)device_b_array, kLdb, kBatch);
    default:
        return cublasZtrsmBatched(handle, side, uplo, trans, diag,
                                  kM, kN, alpha,
                                  (const cuDoubleComplex *const *)device_a_array, kLda,
                                  (cuDoubleComplex *const *)device_b_array, kLdb, kBatch);
    }
}

static int
run_case(cublasHandle_t handle,
         cudaStream_t stream,
         int type,
         int batched,
         cublasSideMode_t side,
         cublasFillMode_t uplo,
         cublasOperation_t trans,
         cublasDiagType_t diag,
         cublasPointerMode_t pointer_mode,
         int alpha_zero)
{
    const int batch_count = batched ? kBatch : 1;
    const int order = side == CUBLAS_SIDE_LEFT ? kM : kN;
    const int is_double = trsm_test_is_double(type);
    const int is_complex = trsm_test_is_complex(type);
    const size_t element_bytes = trsm_test_element_bytes(type);
    const size_t a_stride = (size_t)kLda * (size_t)order + kGap;
    const size_t b_stride = (size_t)kLdb * kN + kGap;
    const size_t a_count = (size_t)batch_count * a_stride;
    const size_t b_count = (size_t)batch_count * b_stride;
    const size_t a_bytes = a_count * element_bytes;
    const size_t b_bytes = b_count * element_bytes;
    const size_t alpha_bytes = element_bytes;
    nvk_trsm_test_value alpha = alpha_value(type, alpha_zero);
    void *host_a = malloc(a_bytes);
    void *host_b = malloc(b_bytes);
    void *host_expected = malloc(b_bytes);
    void *host_actual = malloc(b_bytes);
    void *device_a = NULL, *device_b = NULL, *device_alpha = NULL;
    void *device_a_array = NULL, *device_b_array = NULL;
    const void *host_a_array[kBatch];
    void *host_b_array[kBatch];
    unsigned char host_alpha[sizeof(cuDoubleComplex)];
    int passed = 0;

    if (!host_a || !host_b || !host_expected || !host_actual) {
        fprintf(stderr, "TRSM fixture host allocation failed\n");
        goto cleanup;
    }
    fill_case_matrices(host_a, host_b, type, batch_count,
                       side, uplo, trans, diag, alpha_zero, alpha);
    memcpy(host_expected, host_b, b_bytes);
    if (alpha_zero) {
        for (int batch = 0; batch < batch_count; ++batch)
            for (int column = 0; column < kN; ++column)
                for (int row = 0; row < kM; ++row)
                    nvk_trsm_test_store((unsigned char *)host_expected +
                            (size_t)batch * b_stride * element_bytes,
                        (size_t)row + (size_t)column * kLdb,
                        is_double, is_complex,
                        (nvk_trsm_test_value){ 0.0, 0.0 });
    } else {
        for (int batch = 0; batch < batch_count; ++batch) {
            const void *a = (const unsigned char *)host_a +
                            (size_t)batch * a_stride * element_bytes;
            void *b = (unsigned char *)host_expected +
                      (size_t)batch * b_stride * element_bytes;
            nvk_trsm_test_solve(a, b, kM, kN, kLda, kLdb,
                                side, uplo, trans, diag,
                                is_double, is_complex, alpha);
            for (int column = 0; column < kN; ++column) {
                for (int row = 0; row < kM; ++row) {
                    const nvk_trsm_test_value got = nvk_trsm_test_load(
                        b, (size_t)row + (size_t)column * kLdb,
                        is_double, is_complex);
                    const nvk_trsm_test_value expected =
                        nvk_trsm_test_solution_value(batch, row, column, is_complex);
                    if (!nvk_trsm_test_close(got, expected, is_double)) {
                        fprintf(stderr, "CPU oracle mismatch before GPU call\n");
                        goto cleanup;
                    }
                }
            }
        }
    }
    nvk_trsm_test_store(host_alpha, 0, is_double, is_complex, alpha);

    if (!check_cuda(cudaMalloc(&device_a, a_bytes), "cudaMalloc A") ||
        !check_cuda(cudaMalloc(&device_b, b_bytes), "cudaMalloc B") ||
        !check_cuda(cudaMalloc(&device_alpha, alpha_bytes), "cudaMalloc alpha") ||
        !check_cuda(cudaMemcpy(device_a, host_a, a_bytes, cudaMemcpyHostToDevice),
                    "upload A") ||
        !check_cuda(cudaMemcpy(device_alpha, host_alpha, alpha_bytes,
                               cudaMemcpyHostToDevice), "upload alpha"))
        goto cleanup;

    if (batched) {
        if (!check_cuda(cudaMalloc(&device_a_array,
                                   (size_t)batch_count * sizeof(void *)),
                        "cudaMalloc A pointer array") ||
            !check_cuda(cudaMalloc(&device_b_array,
                                   (size_t)batch_count * sizeof(void *)),
                        "cudaMalloc B pointer array"))
            goto cleanup;
        for (int batch = 0; batch < batch_count; ++batch) {
            host_a_array[batch] = (const unsigned char *)device_a +
                                  (size_t)batch * a_stride * element_bytes;
            host_b_array[batch] = (unsigned char *)device_b +
                                  (size_t)batch * b_stride * element_bytes;
        }
        if (!check_cuda(cudaMemcpy(device_a_array, host_a_array,
                                   (size_t)batch_count * sizeof(void *),
                                   cudaMemcpyHostToDevice), "upload A pointer array") ||
            !check_cuda(cudaMemcpy(device_b_array, host_b_array,
                                   (size_t)batch_count * sizeof(void *),
                                   cudaMemcpyHostToDevice), "upload B pointer array"))
            goto cleanup;
    }

    if (!check_blas(cublasSetStream_v2(handle, stream), "cublasSetStream") ||
        !check_blas(cublasSetPointerMode_v2(handle, pointer_mode),
                    "cublasSetPointerMode"))
        goto cleanup;
    for (int repeat = 0; repeat < 1; ++repeat) {
        if (!check_cuda(cudaMemcpy(device_b, host_b, b_bytes, cudaMemcpyHostToDevice),
                        "reset B"))
            goto cleanup;
        const void *alpha_argument = pointer_mode == CUBLAS_POINTER_MODE_DEVICE
            ? device_alpha : host_alpha;
        const cublasStatus_t status = call_trsm(
            type, batched, handle, side, uplo, trans, diag, alpha_argument,
            device_a, device_b, device_a_array, device_b_array);
        if (!check_blas(status, batched ? "typed TRSM batched" : "typed TRSM") ||
            !check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize") ||
            !check_cuda(cudaMemcpy(host_actual, device_b, b_bytes,
                                   cudaMemcpyDeviceToHost), "download B"))
            goto cleanup;

        for (int batch = 0; batch < batch_count; ++batch) {
            const unsigned char *expected = (const unsigned char *)host_expected +
                (size_t)batch * b_stride * element_bytes;
            const unsigned char *actual = (const unsigned char *)host_actual +
                (size_t)batch * b_stride * element_bytes;
            for (int column = 0; column < kN; ++column) {
                for (int row = 0; row < kLdb; ++row) {
                    const size_t index = (size_t)row + (size_t)column * kLdb;
                    if (row < kM) {
                        const nvk_trsm_test_value got = nvk_trsm_test_load(
                            actual, index, is_double, is_complex);
                        const nvk_trsm_test_value want = nvk_trsm_test_load(
                            expected, index, is_double, is_complex);
                        if (!nvk_trsm_test_close(got, want, is_double)) {
                            fprintf(stderr,
                                "TRSM mismatch type=%d batched=%d side=%d uplo=%d trans=%d diag=%d pointer_mode=%d batch=%d row=%d col=%d\n",
                                type, batched, side, uplo, trans, diag,
                                pointer_mode, batch, row, column);
                            goto cleanup;
                        }
                    } else if (memcmp(actual + index * element_bytes,
                                      expected + index * element_bytes,
                                      element_bytes) != 0) {
                        fprintf(stderr, "TRSM changed B leading-dimension padding\n");
                        goto cleanup;
                    }
                }
            }
            const size_t matrix_elements = (size_t)kLdb * kN;
            for (size_t index = matrix_elements; index < b_stride; ++index)
                if (memcmp(actual + index * element_bytes,
                           expected + index * element_bytes,
                           element_bytes) != 0) {
                    fprintf(stderr, "TRSM changed B batch gap\n");
                    goto cleanup;
                }
        }
    }
    passed = 1;

cleanup:
    if (device_b_array)
        (void)cudaFree(device_b_array);
    if (device_a_array)
        (void)cudaFree(device_a_array);
    if (device_alpha)
        (void)cudaFree(device_alpha);
    if (device_b)
        (void)cudaFree(device_b);
    if (device_a)
        (void)cudaFree(device_a);
    free(host_actual);
    free(host_expected);
    free(host_b);
    free(host_a);
    return passed;
}

int
main(void)
{
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        puts("SKIP: no CUDA device available");
        return 77;
    }
    cublasHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    if (!check_blas(cublasCreate_v2(&handle), "cublasCreate") ||
        !check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate"))
        return 1;

    int passed = 1;
    for (int type = kTypeS; type <= kTypeZ; ++type) {
        const int batched_last = type == kTypeS ? 0 : 1;
        for (int batched = 0; batched <= batched_last; ++batched) {
            for (int side = CUBLAS_SIDE_LEFT; side <= CUBLAS_SIDE_RIGHT; ++side) {
                for (int uplo = CUBLAS_FILL_MODE_LOWER;
                     uplo <= CUBLAS_FILL_MODE_UPPER; ++uplo) {
                    for (int trans = CUBLAS_OP_N; trans <= CUBLAS_OP_C; ++trans) {
                        for (int diag = CUBLAS_DIAG_NON_UNIT;
                             diag <= CUBLAS_DIAG_UNIT; ++diag) {
                            for (int mode = CUBLAS_POINTER_MODE_HOST;
                                 mode <= CUBLAS_POINTER_MODE_DEVICE; ++mode) {
                                if (!run_case(handle, stream, type, batched,
                                              (cublasSideMode_t)side,
                                              (cublasFillMode_t)uplo,
                                              (cublasOperation_t)trans,
                                              (cublasDiagType_t)diag,
                                              (cublasPointerMode_t)mode, 0))
                                    passed = 0;
                            }
                        }
                    }
                }
            }
        }
    }
    for (int type = kTypeS; type <= kTypeZ; ++type) {
        const int batched_last = type == kTypeS ? 0 : 1;
        for (int batched = 0; batched <= batched_last; ++batched) {
            for (int mode = CUBLAS_POINTER_MODE_HOST;
                 mode <= CUBLAS_POINTER_MODE_DEVICE; ++mode) {
                if (!run_case(handle, stream, type, batched,
                              CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                              CUBLAS_OP_N, CUBLAS_DIAG_UNIT,
                              (cublasPointerMode_t)mode, 1))
                    passed = 0;
            }
        }
    }

    if (!check_blas(cublasDestroy_v2(handle), "cublasDestroy"))
        passed = 0;
    if (!check_cuda(cudaStreamDestroy(stream), "cudaStreamDestroy"))
        passed = 0;
    if (passed)
        puts("PASS: typed TRSM N/T/C, side/fill/diag, host/device alpha, batched C/D/Z and guards");
    return passed ? 0 : 1;
}
