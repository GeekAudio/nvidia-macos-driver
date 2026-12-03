#include <cuda_runtime_api.h>
#include <cusolverDn.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kGuard = 2, kMaxM = 8, kMaxN = 4 };
static const double kSentinel = -819.5;

typedef struct rotation { int left, right; double cosine, sine; } rotation;

static const rotation kLowQ[] = {
    {0, 4, .8, .6}, {1, 3, .6, -.8}, {2, 5, .8, -.6},
    {0, 2, .6, .8}, {3, 5, .8, .6}
};
static const rotation kLowV[] = {{0, 3, .8, -.6}, {1, 2, .6, .8}, {0, 1, .8, .6}};
static const rotation kFullQ[] = {
    {0, 4, .8, .6}, {1, 3, .6, -.8}, {0, 2, .8, -.6},
    {2, 4, .6, .8}, {1, 2, .8, .6}
};
static const rotation kFullV[] = {{0, 2, .8, -.6}, {0, 1, .6, .8}, {1, 2, .8, .6}};

static int check_cuda(cudaError_t status, const char *where)
{
    if (status == cudaSuccess)
        return 1;
    fprintf(stderr, "%s: CUDA %d (%s)\n", where, (int)status, cudaGetErrorString(status));
    return 0;
}

static size_t width_of(int fp64) { return fp64 ? sizeof(double) : sizeof(float); }
static void store(void *data, int fp64, size_t index, double value)
{
    if (fp64) ((double *)data)[index] = value;
    else ((float *)data)[index] = (float)value;
}
static double load(const void *data, int fp64, size_t index)
{
    return fp64 ? ((const double *)data)[index] : ((const float *)data)[index];
}

static void identity(double *matrix, int n)
{
    memset(matrix, 0, (size_t)n * n * sizeof(*matrix));
    for (int i = 0; i < n; ++i) matrix[i + (size_t)i * n] = 1.0;
}

static void rotate_columns(double *matrix, int rows, const rotation *rotations,
                           size_t count)
{
    for (size_t index = 0; index < count; ++index) {
        const rotation r = rotations[index];
        for (int row = 0; row < rows; ++row) {
            const size_t left = (size_t)row + (size_t)r.left * rows;
            const size_t right = (size_t)row + (size_t)r.right * rows;
            const double x = matrix[left], y = matrix[right];
            matrix[left] = r.cosine * x - r.sine * y;
            matrix[right] = r.sine * x + r.cosine * y;
        }
    }
}

static void make_fixture(int low_rank, int *m_out, int *n_out,
                         double singular[kMaxN], double matrix[kMaxM * kMaxN])
{
    const int m = low_rank ? 6 : 5;
    const int n = low_rank ? 4 : 3;
    double q[kMaxM * kMaxM], v[kMaxN * kMaxN];
    identity(q, m);
    identity(v, n);
    if (low_rank) {
        rotate_columns(q, m, kLowQ, sizeof(kLowQ) / sizeof(kLowQ[0]));
        rotate_columns(v, n, kLowV, sizeof(kLowV) / sizeof(kLowV[0]));
        singular[0] = 5.5; singular[1] = 1.25; singular[2] = 0.0; singular[3] = 0.0;
    } else {
        rotate_columns(q, m, kFullQ, sizeof(kFullQ) / sizeof(kFullQ[0]));
        rotate_columns(v, n, kFullV, sizeof(kFullV) / sizeof(kFullV[0]));
        singular[0] = 7.0; singular[1] = 2.0; singular[2] = 0.5;
    }
    for (int column = 0; column < n; ++column)
        for (int row = 0; row < m; ++row) {
            double value = 0.0;
            for (int k = 0; k < n; ++k)
                value += q[row + (size_t)k * m] * singular[k] * v[column + (size_t)k * n];
            matrix[row + (size_t)column * m] = value;
        }
    *m_out = m; *n_out = n;
}

static cusolverStatus_t query(cusolverDnHandle_t handle, int fp64,
                              int m, int n, int *lwork)
{
    return fp64 ? cusolverDnDgesvd_bufferSize(handle, m, n, lwork)
                : cusolverDnSgesvd_bufferSize(handle, m, n, lwork);
}

static cusolverStatus_t decompose(cusolverDnHandle_t handle, int fp64,
                                  signed char jobu, signed char jobvt,
                                  int m, int n, void *a, int lda, void *s,
                                  void *u, int ldu, void *vt, int ldvt,
                                  void *work, int lwork, void *rwork, int *info)
{
    return fp64
        ? cusolverDnDgesvd(handle, jobu, jobvt, m, n, a, lda, s, u, ldu,
                           vt, ldvt, work, lwork, rwork, info)
        : cusolverDnSgesvd(handle, jobu, jobvt, m, n, a, lda, s, u, ldu,
                           vt, ldvt, work, lwork, rwork, info);
}

static int check_padding(const void *data, int fp64, int rows, int columns,
                         int ld, size_t guard, size_t total)
{
    if (load(data, fp64, 0) != kSentinel || load(data, fp64, 1) != kSentinel ||
        load(data, fp64, total - 1) != kSentinel)
        return 0;
    for (int column = 0; column < columns; ++column)
        for (int row = rows; row < ld; ++row)
            if (load(data, fp64, guard + (size_t)row + (size_t)column * ld) != kSentinel)
                return 0;
    return 1;
}

static int run_case(cusolverDnHandle_t handle, int fp64, int low_rank,
                    signed char jobu, signed char jobvt)
{
    int m, n, lwork = -1, info = 0x51515151;
    double expected[kMaxN], input[kMaxM * kMaxN];
    make_fixture(low_rank, &m, &n, expected, input);
    const int lda = m + 2, ldu = m + 1, ldvt = n + 2;
    const size_t width = width_of(fp64), guard = kGuard;
    const size_t a_count = 2 * guard + (size_t)lda * n;
    const size_t s_count = 2 * guard + (size_t)n;
    const size_t u_count = 2 * guard + (size_t)ldu * m;
    const size_t vt_count = 2 * guard + (size_t)ldvt * n;
    const size_t work_count = 2 * guard + (size_t)(m * n + n * n);
    const size_t rwork_count = 2 * guard + (size_t)(n - 1);
    void *host_a = malloc(a_count * width), *host_s = malloc(s_count * width);
    void *host_u = jobu == 'A' || jobu == 'S' ? malloc(u_count * width) : NULL;
    void *host_vt = jobvt == 'A' || jobvt == 'S' ? malloc(vt_count * width) : NULL;
    void *host_work = malloc(work_count * width), *host_rwork = malloc(rwork_count * width);
    void *device_a = NULL, *device_s = NULL, *device_u = NULL, *device_vt = NULL;
    void *device_work = NULL, *device_rwork = NULL;
    int *device_info_storage = NULL, *device_info = NULL;
    int passed = 0;

#define CUDA_TRY(call) do { if (!check_cuda((call), #call)) goto cleanup; } while (0)
#define SOLVER_TRY(call) do { \
    cusolverStatus_t status_ = (call); \
    if (status_ != CUSOLVER_STATUS_SUCCESS) { \
        fprintf(stderr, "%s failed: cuSOLVER %d\n", #call, (int)status_); \
        goto cleanup; \
    } \
} while (0)

    if (!host_a || !host_s || !host_work || !host_rwork ||
        ((jobu == 'A' || jobu == 'S') && !host_u) ||
        ((jobvt == 'A' || jobvt == 'S') && !host_vt))
        goto cleanup;
    for (size_t i = 0; i < a_count; ++i) store(host_a, fp64, i, kSentinel);
    for (size_t i = 0; i < s_count; ++i) store(host_s, fp64, i, kSentinel);
    if (host_u) for (size_t i = 0; i < u_count; ++i) store(host_u, fp64, i, kSentinel);
    if (host_vt) for (size_t i = 0; i < vt_count; ++i) store(host_vt, fp64, i, kSentinel);
    for (size_t i = 0; i < work_count; ++i) store(host_work, fp64, i, kSentinel);
    for (size_t i = 0; i < rwork_count; ++i) store(host_rwork, fp64, i, kSentinel);
    for (int column = 0; column < n; ++column)
        for (int row = 0; row < m; ++row)
            store(host_a, fp64, guard + (size_t)row + (size_t)column * lda,
                  input[row + (size_t)column * m]);

    SOLVER_TRY(query(handle, fp64, m, n, &lwork));
    if (lwork != m * n + n * n) {
        fprintf(stderr, "gesvd workspace %d, expected %d\n", lwork, m * n + n * n);
        goto cleanup;
    }
    CUDA_TRY(cudaMalloc(&device_a, a_count * width));
    CUDA_TRY(cudaMalloc(&device_s, s_count * width));
    if (host_u) CUDA_TRY(cudaMalloc(&device_u, u_count * width));
    if (host_vt) CUDA_TRY(cudaMalloc(&device_vt, vt_count * width));
    CUDA_TRY(cudaMalloc(&device_work, work_count * width));
    CUDA_TRY(cudaMalloc(&device_rwork, rwork_count * width));
    CUDA_TRY(cudaMalloc((void **)&device_info_storage, 3 * sizeof(*device_info)));
    device_info = device_info_storage + 1;
    CUDA_TRY(cudaMemcpy(device_a, host_a, a_count * width, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_s, host_s, s_count * width, cudaMemcpyHostToDevice));
    if (host_u) CUDA_TRY(cudaMemcpy(device_u, host_u, u_count * width, cudaMemcpyHostToDevice));
    if (host_vt) CUDA_TRY(cudaMemcpy(device_vt, host_vt, vt_count * width, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_work, host_work, work_count * width, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_rwork, host_rwork, rwork_count * width, cudaMemcpyHostToDevice));
    {
        const int guarded_info[3] = {0x31313131, info, 0x41414141};
        CUDA_TRY(cudaMemcpy(device_info_storage, guarded_info, sizeof(guarded_info),
                            cudaMemcpyHostToDevice));
    }

    SOLVER_TRY(decompose(handle, fp64, jobu, jobvt, m, n,
        (char *)device_a + guard * width, lda,
        (char *)device_s + guard * width,
        device_u ? (char *)device_u + guard * width : NULL, ldu,
        device_vt ? (char *)device_vt + guard * width : NULL, ldvt,
        (char *)device_work + guard * width, lwork,
        (char *)device_rwork + guard * width, device_info));
    CUDA_TRY(cudaMemcpy(host_a, device_a, a_count * width, cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_s, device_s, s_count * width, cudaMemcpyDeviceToHost));
    if (host_u) CUDA_TRY(cudaMemcpy(host_u, device_u, u_count * width, cudaMemcpyDeviceToHost));
    if (host_vt) CUDA_TRY(cudaMemcpy(host_vt, device_vt, vt_count * width, cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_work, device_work, work_count * width, cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_rwork, device_rwork, rwork_count * width, cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(&info, device_info, sizeof(info), cudaMemcpyDeviceToHost));
    if (info != 0) { fprintf(stderr, "gesvd wrote devInfo=%d\n", info); goto cleanup; }

    const double tolerance = fp64 ? 2.0e-10 : 7.5e-5;
    for (int k = 0; k < n; ++k) {
        const double value = load(host_s, fp64, guard + (size_t)k);
        if (value < 0.0 || (k && value > load(host_s, fp64, guard + (size_t)k - 1)) ||
            fabs(value - expected[k]) > tolerance) {
            fprintf(stderr, "gesvd singular value %d: %.17g expected %.17g\n",
                    k, value, expected[k]);
            goto cleanup;
        }
    }
    if (jobu != 'N' && jobvt != 'N') {
        const void *u_data = jobu == 'O' ? host_a : host_u;
        const void *vt_data = jobvt == 'O' ? host_a : host_vt;
        const int u_ld = jobu == 'O' ? lda : ldu;
        const int vt_ld = jobvt == 'O' ? lda : ldvt;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
                double reconstructed = 0.0;
                for (int k = 0; k < n; ++k)
                    reconstructed += load(u_data, fp64, guard + (size_t)i +
                        (size_t)k * u_ld) * load(host_s, fp64, guard + (size_t)k) *
                        load(vt_data, fp64, guard + (size_t)k + (size_t)j * vt_ld);
                if (fabs(reconstructed - input[i + (size_t)j * m]) > tolerance * 4.0) {
                    fprintf(stderr, "gesvd reconstruction mismatch at (%d,%d)\n", i, j);
                    goto cleanup;
                }
            }
        const int u_columns_to_check = jobu == 'A' ? m : n;
        for (int i = 0; i < u_columns_to_check; ++i)
            for (int j = 0; j < u_columns_to_check; ++j) {
                double dot = 0.0;
                for (int row = 0; row < m; ++row)
                    dot += load(u_data, fp64, guard + (size_t)row + (size_t)i * u_ld) *
                           load(u_data, fp64, guard + (size_t)row + (size_t)j * u_ld);
                if (fabs(dot - (i == j ? 1.0 : 0.0)) > tolerance * 2.0) {
                    fprintf(stderr, "gesvd U orthogonality mismatch\n"); goto cleanup;
                }
            }
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                double dot = 0.0;
                for (int column = 0; column < n; ++column)
                    dot += load(vt_data, fp64, guard + (size_t)i + (size_t)column * vt_ld) *
                           load(vt_data, fp64, guard + (size_t)j + (size_t)column * vt_ld);
                if (fabs(dot - (i == j ? 1.0 : 0.0)) > tolerance * 2.0) {
                    fprintf(stderr, "gesvd VT orthogonality mismatch\n"); goto cleanup;
                }
            }
    }
    if (load(host_s, fp64, 0) != kSentinel ||
        load(host_s, fp64, s_count - 1) != kSentinel ||
        load(host_work, fp64, 0) != kSentinel ||
        load(host_work, fp64, work_count - 1) != kSentinel ||
        load(host_rwork, fp64, 0) != kSentinel ||
        load(host_rwork, fp64, rwork_count - 1) != kSentinel ||
        !check_padding(host_a, fp64, m, n, lda, guard, a_count) ||
        (host_u && !check_padding(host_u, fp64, m, m, ldu, guard, u_count)) ||
        (host_vt && !check_padding(host_vt, fp64, n, n, ldvt, guard, vt_count))) {
        fprintf(stderr, "gesvd guard/padding changed\n"); goto cleanup;
    }
    {
        int guarded_info[3];
        CUDA_TRY(cudaMemcpy(guarded_info, device_info_storage, sizeof(guarded_info),
                            cudaMemcpyDeviceToHost));
        if (guarded_info[0] != 0x31313131 || guarded_info[1] != 0 ||
            guarded_info[2] != 0x41414141) {
            fprintf(stderr, "gesvd devInfo guard/value changed\n"); goto cleanup;
        }
    }
    passed = 1;
cleanup:
    if (device_a) cudaFree(device_a);
    if (device_s) cudaFree(device_s);
    if (device_u) cudaFree(device_u);
    if (device_vt) cudaFree(device_vt);
    if (device_work) cudaFree(device_work);
    if (device_rwork) cudaFree(device_rwork);
    if (device_info_storage) cudaFree(device_info_storage);
    free(host_a); free(host_s); free(host_u); free(host_vt); free(host_work); free(host_rwork);
#undef SOLVER_TRY
#undef CUDA_TRY
    return passed;
}

static int run_invalid_cases(cusolverDnHandle_t handle, int fp64)
{
    const size_t width = width_of(fp64);
    void *a = NULL, *s = NULL, *u = NULL, *vt = NULL, *work = NULL, *rwork = NULL;
    int *info_storage = NULL;
    int *info = NULL;
    int passed = 0;
    const int sentinel[3] = {0x31313131, 0x51515151, 0x41414141};
    if (!check_cuda(cudaMalloc(&a, 128 * width), "invalid a allocation") ||
        !check_cuda(cudaMalloc(&s, 32 * width), "invalid s allocation") ||
        !check_cuda(cudaMalloc(&u, 128 * width), "invalid u allocation") ||
        !check_cuda(cudaMalloc(&vt, 32 * width), "invalid vt allocation") ||
        !check_cuda(cudaMalloc(&work, 128 * width), "invalid work allocation") ||
        !check_cuda(cudaMalloc(&rwork, 32 * width), "invalid rwork allocation") ||
        !check_cuda(cudaMalloc((void **)&info_storage, sizeof(sentinel)), "invalid info allocation"))
        goto cleanup;
    info = info_storage + 1;

    /* m<n reports the offending n argument through device devInfo. */
    {
        int values[3] = {0, sentinel[1], 0};
        if (!check_cuda(cudaMemcpy(info_storage, values, sizeof(values), cudaMemcpyHostToDevice),
                        "initialize invalid info")) goto cleanup;
        const cusolverStatus_t status = decompose(handle, fp64, 'S', 'S', 2, 3,
            a, 2, s, u, 2, vt, 3, work, 64, rwork, info);
        if (status != CUSOLVER_STATUS_INVALID_VALUE ||
            !check_cuda(cudaMemcpy(values, info_storage, sizeof(values), cudaMemcpyDeviceToHost),
                        "copy m<n info") || values[0] != 0 || values[1] != -4 || values[2] != 0) {
            fprintf(stderr, "gesvd m<n status/info mismatch (%d, %d)\n", (int)status, values[1]);
            goto cleanup;
        }
    }
    {
        int values[3] = {0, sentinel[1], 0};
        if (!check_cuda(cudaMemcpy(info_storage, values, sizeof(values), cudaMemcpyHostToDevice),
                        "initialize both-O info")) goto cleanup;
        const cusolverStatus_t status = decompose(handle, fp64, 'O', 'O', 4, 2,
            a, 4, s, NULL, 4, NULL, 2, work, 64, rwork, info);
        if (status != CUSOLVER_STATUS_INVALID_VALUE ||
            !check_cuda(cudaMemcpy(values, info_storage, sizeof(values), cudaMemcpyDeviceToHost),
                        "copy both-O info") || values[1] != -2) {
            fprintf(stderr, "gesvd both-O status/info mismatch (%d, %d)\n", (int)status, values[1]);
            goto cleanup;
        }
    }
    {
        int values[3] = {0, sentinel[1], 0};
        if (!check_cuda(cudaMemcpy(info_storage, values, sizeof(values), cudaMemcpyHostToDevice),
                        "initialize short-work info")) goto cleanup;
        const cusolverStatus_t status = decompose(handle, fp64, 'S', 'S', 4, 2,
            a, 4, s, u, 4, vt, 2, work, 11, rwork, info);
        if (status != CUSOLVER_STATUS_INVALID_VALUE ||
            !check_cuda(cudaMemcpy(values, info_storage, sizeof(values), cudaMemcpyDeviceToHost),
                        "copy short-work info") || values[1] != -13) {
            fprintf(stderr, "gesvd short-work status/info mismatch (%d, %d)\n", (int)status, values[1]);
            goto cleanup;
        }
    }
    passed = 1;
cleanup:
    if (a) cudaFree(a);
    if (s) cudaFree(s);
    if (u) cudaFree(u);
    if (vt) cudaFree(vt);
    if (work) cudaFree(work);
    if (rwork) cudaFree(rwork);
    if (info_storage) cudaFree(info_storage);
    return passed;
}

int main(void)
{
    cusolverDnHandle_t handle = NULL;
    if (cusolverDnCreate(&handle) != CUSOLVER_STATUS_SUCCESS)
        return 1;
    int passed = 1;
    for (int fp64 = 0; fp64 <= 1; ++fp64) {
        passed &= run_case(handle, fp64, 1, 'A', 'A');
        passed &= run_case(handle, fp64, 0, 'S', 'S');
        passed &= run_case(handle, fp64, 0, 'O', 'S');
        passed &= run_case(handle, fp64, 0, 'S', 'O');
        passed &= run_case(handle, fp64, 0, 'N', 'N');
        passed &= run_invalid_cases(handle, fp64);
    }
    cusolverDnDestroy(handle);
    if (!passed)
        return 1;
    puts("S/D gesvd low-rank/full-rank, A/S/O/N modes, V-transpose orientation and guards passed");
    return 0;
}
