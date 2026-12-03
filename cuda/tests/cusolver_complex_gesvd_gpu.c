#include <cuda_runtime_api.h>
#include <cusolverDn.h>

#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kM = 5, kN = 3, kGuard = 2 };
static const double kSentinelReal = 1105.25;
static const double kSentinelImag = -905.5;

static int check_cuda(cudaError_t status, const char *where)
{
    if (status == cudaSuccess)
        return 1;
    fprintf(stderr, "%s: CUDA %d (%s)\n", where, (int)status,
            cudaGetErrorString(status));
    return 0;
}

static double complex load_complex(const void *data, int fp64, size_t index)
{
    if (fp64) {
        const cuDoubleComplex value = ((const cuDoubleComplex *)data)[index];
        return value.x + value.y * I;
    }
    const cuComplex value = ((const cuComplex *)data)[index];
    return (double)value.x + (double)value.y * I;
}

static void store_complex(void *data, int fp64, size_t index,
                          double complex value)
{
    if (fp64) {
        ((cuDoubleComplex *)data)[index].x = creal(value);
        ((cuDoubleComplex *)data)[index].y = cimag(value);
    } else {
        ((cuComplex *)data)[index].x = (float)creal(value);
        ((cuComplex *)data)[index].y = (float)cimag(value);
    }
}

static size_t complex_width(int fp64)
{
    return fp64 ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
}

static size_t real_width(int fp64)
{
    return fp64 ? sizeof(double) : sizeof(float);
}

static double load_real(const void *data, int fp64, size_t index)
{
    return fp64 ? ((const double *)data)[index]
                : (double)((const float *)data)[index];
}

static void store_real(void *data, int fp64, size_t index, double value)
{
    if (fp64)
        ((double *)data)[index] = value;
    else
        ((float *)data)[index] = (float)value;
}

static void fill_complex(void *data, int fp64, size_t count,
                         double real, double imag)
{
    for (size_t index = 0; index < count; ++index)
        store_complex(data, fp64, index, real + imag * I);
}

static void fill_real(void *data, int fp64, size_t count, double value)
{
    for (size_t index = 0; index < count; ++index)
        store_real(data, fp64, index, value);
}

static int complex_is_sentinel(const void *data, int fp64, size_t index)
{
    const double complex value = load_complex(data, fp64, index);
    return creal(value) == kSentinelReal && cimag(value) == kSentinelImag;
}

static void make_matrix(int rank_deficient, double complex matrix[kM * kN],
                        double expected[kN])
{
    const double h = 0.7071067811865475244008443621048490;
    double complex u[kM * kN] = {0};
    double complex v[kN * kN] = {0};
    u[0 + 0 * kM] = h;
    u[1 + 0 * kM] = I * h;
    u[0 + 1 * kM] = I * h;
    u[1 + 1 * kM] = h;
    u[2 + 2 * kM] = 1.0;
    v[0 + 0 * kN] = h;
    v[1 + 0 * kN] = I * h;
    v[0 + 1 * kN] = I * h;
    v[1 + 1 * kN] = h;
    v[2 + 2 * kN] = 1.0;
    expected[0] = 4.0;
    expected[1] = 2.0;
    expected[2] = rank_deficient ? 0.0 : 0.5;
    for (int column = 0; column < kN; ++column) {
        for (int row = 0; row < kM; ++row) {
            double complex value = 0.0;
            for (int inner = 0; inner < kN; ++inner)
                value += u[row + inner * kM] * expected[inner] *
                         conj(v[column + inner * kN]);
            matrix[row + column * kM] = value;
        }
    }
}

static cusolverStatus_t query_workspace(cusolverDnHandle_t handle, int fp64,
                                        int *lwork)
{
    return fp64 ? cusolverDnZgesvd_bufferSize(handle, kM, kN, lwork)
                : cusolverDnCgesvd_bufferSize(handle, kM, kN, lwork);
}

static cusolverStatus_t decompose(
    cusolverDnHandle_t handle, int fp64, signed char jobu, signed char jobvt,
    void *a, void *s, void *u, void *vt, void *work, int lwork, void *rwork,
    int *info)
{
    if (fp64)
        return cusolverDnZgesvd(handle, jobu, jobvt, kM, kN,
            (cuDoubleComplex *)a, kM + 2, (double *)s,
            (cuDoubleComplex *)u, kM + 1, (cuDoubleComplex *)vt, kN + 2,
            (cuDoubleComplex *)work, lwork, (double *)rwork, info);
    return cusolverDnCgesvd(handle, jobu, jobvt, kM, kN,
        (cuComplex *)a, kM + 2, (float *)s, (cuComplex *)u, kM + 1,
        (cuComplex *)vt, kN + 2, (cuComplex *)work, lwork, (float *)rwork,
        info);
}

static int run_case(cusolverDnHandle_t handle, cudaStream_t stream, int fp64,
                    int rank_deficient, signed char jobu, signed char jobvt)
{
    const int lda = kM + 2;
    const int ldu = kM + 1;
    const int ldvt = kN + 2;
    const int u_columns = jobu == 'A' ? kM : kN;
    const int use_u = jobu == 'A' || jobu == 'S';
    const int use_vt = jobvt == 'A' || jobvt == 'S';
    const size_t cwidth = complex_width(fp64);
    const size_t rwidth = real_width(fp64);
    const size_t a_count = 2 * kGuard + (size_t)lda * kN;
    const size_t s_count = 2 * kGuard + kN;
    const size_t u_count = 2 * kGuard + (size_t)ldu * u_columns;
    const size_t vt_count = 2 * kGuard + (size_t)ldvt * kN;
    const size_t work_count = 2 * kGuard + (size_t)(kM * kN + kN * kN);
    const size_t rwork_count = 2 * kGuard + (size_t)(kN - 1);
    void *host_a = malloc(a_count * cwidth);
    void *host_s = malloc(s_count * rwidth);
    void *host_u = use_u ? malloc(u_count * cwidth) : NULL;
    void *host_vt = use_vt ? malloc(vt_count * cwidth) : NULL;
    void *host_work = malloc(work_count * cwidth);
    void *host_rwork = malloc(rwork_count * rwidth);
    void *device_a = NULL, *device_s = NULL, *device_u = NULL, *device_vt = NULL;
    void *device_work = NULL, *device_rwork = NULL;
    int *device_info_storage = NULL;
    int *device_info = NULL;
    double complex source[kM * kN];
    double expected[kN];
    int lwork = -1, info = -1, passed = 0;

#define CUDA_TRY(call) do { \
    if (!check_cuda((call), #call)) goto cleanup; \
} while (0)
#define SOLVER_TRY(call) do { \
    const cusolverStatus_t status_ = (call); \
    if (status_ != CUSOLVER_STATUS_SUCCESS) { \
        fprintf(stderr, "%s returned cuSOLVER status %d\n", #call, \
                (int)status_); \
        goto cleanup; \
    } \
} while (0)

    if (!host_a || !host_s || !host_work || !host_rwork ||
        (use_u && !host_u) || (use_vt && !host_vt)) {
        fprintf(stderr, "host allocation failed for %cgesvd\n",
                fp64 ? 'Z' : 'C');
        goto cleanup;
    }
    fill_complex(host_a, fp64, a_count, kSentinelReal, kSentinelImag);
    fill_real(host_s, fp64, s_count, kSentinelReal);
    if (host_u)
        fill_complex(host_u, fp64, u_count, kSentinelReal, kSentinelImag);
    if (host_vt)
        fill_complex(host_vt, fp64, vt_count, kSentinelReal, kSentinelImag);
    fill_complex(host_work, fp64, work_count, kSentinelReal, kSentinelImag);
    fill_real(host_rwork, fp64, rwork_count, kSentinelReal);
    make_matrix(rank_deficient, source, expected);
    for (int column = 0; column < kN; ++column)
        for (int row = 0; row < kM; ++row)
            store_complex(host_a, fp64,
                kGuard + (size_t)row + (size_t)column * lda,
                source[row + column * kM]);

    SOLVER_TRY(query_workspace(handle, fp64, &lwork));
    if (lwork != kM * kN + kN * kN) {
        fprintf(stderr, "%cgesvd lwork=%d expected=%d\n",
                fp64 ? 'Z' : 'C', lwork, kM * kN + kN * kN);
        goto cleanup;
    }
    CUDA_TRY(cudaMalloc(&device_a, a_count * cwidth));
    CUDA_TRY(cudaMalloc(&device_s, s_count * rwidth));
    if (host_u)
        CUDA_TRY(cudaMalloc(&device_u, u_count * cwidth));
    if (host_vt)
        CUDA_TRY(cudaMalloc(&device_vt, vt_count * cwidth));
    CUDA_TRY(cudaMalloc(&device_work, work_count * cwidth));
    CUDA_TRY(cudaMalloc(&device_rwork, rwork_count * rwidth));
    CUDA_TRY(cudaMalloc((void **)&device_info_storage, 3 * sizeof(int)));
    device_info = device_info_storage + 1;
    CUDA_TRY(cudaMemcpy(device_a, host_a, a_count * cwidth,
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_s, host_s, s_count * rwidth,
                        cudaMemcpyHostToDevice));
    if (host_u)
        CUDA_TRY(cudaMemcpy(device_u, host_u, u_count * cwidth,
                            cudaMemcpyHostToDevice));
    if (host_vt)
        CUDA_TRY(cudaMemcpy(device_vt, host_vt, vt_count * cwidth,
                            cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_work, host_work, work_count * cwidth,
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_rwork, host_rwork, rwork_count * rwidth,
                        cudaMemcpyHostToDevice));
    {
        const int guarded_info[3] = {0x31313131, 0x51515151, 0x41414141};
        CUDA_TRY(cudaMemcpy(device_info_storage, guarded_info,
                            sizeof(guarded_info), cudaMemcpyHostToDevice));
    }

    SOLVER_TRY(decompose(handle, fp64, jobu, jobvt,
        (char *)device_a + kGuard * cwidth,
        (char *)device_s + kGuard * rwidth,
        device_u ? (char *)device_u + kGuard * cwidth : NULL,
        device_vt ? (char *)device_vt + kGuard * cwidth : NULL,
        (char *)device_work + kGuard * cwidth, lwork,
        (char *)device_rwork + kGuard * rwidth, device_info));
    CUDA_TRY(cudaStreamSynchronize(stream));
    CUDA_TRY(cudaMemcpy(host_a, device_a, a_count * cwidth,
                        cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_s, device_s, s_count * rwidth,
                        cudaMemcpyDeviceToHost));
    if (host_u)
        CUDA_TRY(cudaMemcpy(host_u, device_u, u_count * cwidth,
                            cudaMemcpyDeviceToHost));
    if (host_vt)
        CUDA_TRY(cudaMemcpy(host_vt, device_vt, vt_count * cwidth,
                            cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_work, device_work, work_count * cwidth,
                        cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_rwork, device_rwork, rwork_count * rwidth,
                        cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    if (info != 0) {
        fprintf(stderr, "%cgesvd jobs=%c%c devInfo=%d\n",
                fp64 ? 'Z' : 'C', jobu, jobvt, info);
        goto cleanup;
    }

    const double tolerance = fp64 ? 2.0e-10 : 1.0e-4;
    for (int index = 0; index < kN; ++index) {
        const double value = load_real(host_s, fp64, kGuard + (size_t)index);
        if (!isfinite(value) || value < 0.0 ||
            fabs(value - expected[index]) > tolerance ||
            (index && value > load_real(host_s, fp64,
                                        kGuard + (size_t)index - 1))) {
            fprintf(stderr, "%cgesvd singular[%d]=%.17g expected %.17g\n",
                    fp64 ? 'Z' : 'C', index, value, expected[index]);
            goto cleanup;
        }
    }

    if (jobu != 'N' && jobvt != 'N') {
        const void *u_data = jobu == 'O' ? host_a : host_u;
        const void *vt_data = jobvt == 'O' ? host_a : host_vt;
        const int u_ld = jobu == 'O' ? lda : ldu;
        const int vt_ld = jobvt == 'O' ? lda : ldvt;
        for (int column = 0; column < kN; ++column) {
            for (int row = 0; row < kM; ++row) {
                double complex reconstructed = 0.0;
                for (int inner = 0; inner < kN; ++inner) {
                    const double u = load_real(host_s, fp64,
                                               kGuard + (size_t)inner);
                    reconstructed += load_complex(u_data, fp64,
                        kGuard + (size_t)row + (size_t)inner * u_ld) * u *
                        load_complex(vt_data, fp64,
                            kGuard + (size_t)inner +
                            (size_t)column * vt_ld);
                }
                if (cabs(reconstructed - source[row + column * kM]) >
                    tolerance * 4.0) {
                    fprintf(stderr, "%cgesvd reconstruction error (%d,%d)\n",
                            fp64 ? 'Z' : 'C', row, column);
                    goto cleanup;
                }
            }
        }
    }

    if (use_u) {
        const int columns = jobu == 'A' ? kM : kN;
        for (int left = 0; left < columns; ++left) {
            for (int right = 0; right < columns; ++right) {
                double complex dot = 0.0;
                for (int row = 0; row < kM; ++row)
                    dot += conj(load_complex(host_u, fp64, kGuard +
                        (size_t)row + (size_t)left * ldu)) *
                        load_complex(host_u, fp64, kGuard + (size_t)row +
                        (size_t)right * ldu);
                if (cabs(dot - (left == right ? 1.0 : 0.0)) > tolerance * 2.0) {
                    fprintf(stderr, "%cgesvd U^H U error\n", fp64 ? 'Z' : 'C');
                    goto cleanup;
                }
            }
        }
        for (int column = 0; column < u_columns; ++column)
            for (int row = kM; row < ldu; ++row)
                if (!complex_is_sentinel(host_u, fp64,
                    kGuard + (size_t)row + (size_t)column * ldu)) {
                    fprintf(stderr, "%cgesvd changed U padding\n",
                            fp64 ? 'Z' : 'C');
                    goto cleanup;
                }
    }

    if (use_vt) {
        for (int left = 0; left < kN; ++left) {
            for (int right = 0; right < kN; ++right) {
                double complex dot = 0.0;
                for (int column = 0; column < kN; ++column)
                    dot += load_complex(host_vt, fp64, kGuard + (size_t)left +
                        (size_t)column * ldvt) * conj(load_complex(host_vt,
                        fp64, kGuard + (size_t)right + (size_t)column * ldvt));
                if (cabs(dot - (left == right ? 1.0 : 0.0)) > tolerance * 2.0) {
                    fprintf(stderr, "%cgesvd VT VT^H error\n",
                            fp64 ? 'Z' : 'C');
                    goto cleanup;
                }
            }
        }
        for (int column = 0; column < kN; ++column)
            for (int row = kN; row < ldvt; ++row)
                if (!complex_is_sentinel(host_vt, fp64,
                    kGuard + (size_t)row + (size_t)column * ldvt)) {
                    fprintf(stderr, "%cgesvd changed VT padding\n",
                            fp64 ? 'Z' : 'C');
                    goto cleanup;
                }
    }

    if (!complex_is_sentinel(host_a, fp64, 0) ||
        !complex_is_sentinel(host_a, fp64, a_count - 1) ||
        load_real(host_s, fp64, 0) != kSentinelReal ||
        load_real(host_s, fp64, s_count - 1) != kSentinelReal ||
        load_complex(host_work, fp64, 0) !=
            kSentinelReal + kSentinelImag * I ||
        load_complex(host_work, fp64, work_count - 1) !=
            kSentinelReal + kSentinelImag * I ||
        load_real(host_rwork, fp64, 0) != kSentinelReal ||
        load_real(host_rwork, fp64, rwork_count - 1) != kSentinelReal) {
        fprintf(stderr, "%cgesvd outer guard changed\n", fp64 ? 'Z' : 'C');
        goto cleanup;
    }
    for (int column = 0; column < kN; ++column)
        for (int row = kM; row < lda; ++row)
            if (!complex_is_sentinel(host_a, fp64,
                kGuard + (size_t)row + (size_t)column * lda)) {
                fprintf(stderr, "%cgesvd changed A padding\n",
                        fp64 ? 'Z' : 'C');
                goto cleanup;
            }
    {
        int guard_info[3];
        CUDA_TRY(cudaMemcpy(guard_info, device_info_storage,
                            sizeof(guard_info), cudaMemcpyDeviceToHost));
        if (guard_info[0] != 0x31313131 || guard_info[1] != 0 ||
            guard_info[2] != 0x41414141) {
            fprintf(stderr, "%cgesvd changed devInfo guard\n",
                    fp64 ? 'Z' : 'C');
            goto cleanup;
        }
    }
    printf("PASS %cgesvd jobs=%c%c rank=%s\n", fp64 ? 'Z' : 'C',
           jobu, jobvt, rank_deficient ? "2" : "3");
    passed = 1;

cleanup:
    if (device_a) cudaFree(device_a);
    if (device_s) cudaFree(device_s);
    if (device_u) cudaFree(device_u);
    if (device_vt) cudaFree(device_vt);
    if (device_work) cudaFree(device_work);
    if (device_rwork) cudaFree(device_rwork);
    if (device_info_storage) cudaFree(device_info_storage);
    free(host_a);
    free(host_s);
    free(host_u);
    free(host_vt);
    free(host_work);
    free(host_rwork);
#undef SOLVER_TRY
#undef CUDA_TRY
    return passed;
}

int main(void)
{
    cudaStream_t stream = NULL;
    cusolverDnHandle_t handle = NULL;
    int passed = 1;
    if (!check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate"))
        return 1;
    if (cusolverDnCreate(&handle) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "cusolverDnCreate failed\n");
        passed = 0;
        goto cleanup;
    }
    if (cusolverDnSetStream(handle, stream) != CUSOLVER_STATUS_SUCCESS) {
        fprintf(stderr, "cusolverDnSetStream failed\n");
        passed = 0;
        goto cleanup;
    }
    for (int fp64 = 0; fp64 <= 1; ++fp64) {
        passed &= run_case(handle, stream, fp64, 0, 'S', 'S');
        passed &= run_case(handle, stream, fp64, 1, 'A', 'S');
        passed &= run_case(handle, stream, fp64, 0, 'O', 'S');
        passed &= run_case(handle, stream, fp64, 0, 'S', 'O');
        passed &= run_case(handle, stream, fp64, 0, 'N', 'N');
    }
cleanup:
    if (handle)
        cusolverDnDestroy(handle);
    if (stream)
        cudaStreamDestroy(stream);
    if (passed)
        puts("Complex GESVD GPU fixture passed");
    return passed ? 0 : 1;
}
