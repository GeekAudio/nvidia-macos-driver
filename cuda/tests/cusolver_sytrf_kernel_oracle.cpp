#define NVK_DEVICE static inline
#define __global__
struct nvk_test_dim3 { unsigned int x; };
static nvk_test_dim3 blockIdx = {0};
static nvk_test_dim3 threadIdx = {0};

extern "C" {
#include "../kernels/cusolver/sytrf_host.h"
}
#include "../include/cuComplex.h"
#include "../kernels/cusolver/sytrf.cu"

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct scalar_case {
    cudaDataType type;
    const char *name;
    size_t width;
    double tolerance;
};

static const scalar_case scalar_cases[] = {
    {CUDA_R_32F, "S", sizeof(float), 3e-5},
    {CUDA_R_64F, "D", sizeof(double), 3e-12},
    {CUDA_C_32F, "C", sizeof(cuComplex), 5e-5},
    {CUDA_C_64F, "Z", sizeof(cuDoubleComplex), 5e-12},
};

static bool complex_type(cudaDataType type)
{
    return type == CUDA_C_32F || type == CUDA_C_64F;
}

static std::complex<double> load(cudaDataType type, const void *data, size_t at)
{
    switch (type) {
    case CUDA_R_32F: return ((const float *)data)[at];
    case CUDA_R_64F: return ((const double *)data)[at];
    case CUDA_C_32F: {
        const cuComplex value = ((const cuComplex *)data)[at];
        return {value.x, value.y};
    }
    case CUDA_C_64F: {
        const cuDoubleComplex value = ((const cuDoubleComplex *)data)[at];
        return {value.x, value.y};
    }
    default: return {};
    }
}

static void store(cudaDataType type, void *data, size_t at,
                  std::complex<double> value)
{
    switch (type) {
    case CUDA_R_32F: ((float *)data)[at] = (float)value.real(); break;
    case CUDA_R_64F: ((double *)data)[at] = value.real(); break;
    case CUDA_C_32F:
        ((cuComplex *)data)[at] = {(float)value.real(), (float)value.imag()};
        break;
    case CUDA_C_64F:
        ((cuDoubleComplex *)data)[at] = {value.real(), value.imag()};
        break;
    default: break;
    }
}

static void make_forced_matrix(cudaDataType type, char uplo, void *a,
                               int lda, int n)
{
    const std::complex<double> sentinel(77.0, -31.0);
    for (int col = 0; col < lda * n; ++col)
        store(type, a, (size_t)col, sentinel);
    std::complex<double> matrix[4][4] = {};
    matrix[0][1] = matrix[1][0] = 0.1;
    matrix[1][1] = 3.0;
    matrix[2][2] = 4.0;
    matrix[0][3] = matrix[3][0] = complex_type(type) ? std::complex<double>(1.0, 0.5) : 1.0;
    matrix[1][3] = matrix[3][1] = complex_type(type) ? std::complex<double>(0.3, -0.2) : 0.3;
    matrix[2][3] = matrix[3][2] = complex_type(type) ? std::complex<double>(-0.2, 0.1) : -0.2;
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            if ((uplo == 'L' && row >= col) || (uplo == 'U' && row <= col))
                store(type, a, (size_t)row + (size_t)col * lda, matrix[row][col]);
        }
    }
}

static void make_one_by_one_matrix(cudaDataType type, char uplo, void *a,
                                   int lda, int n)
{
    for (int col = 0; col < lda * n; ++col)
        store(type, a, (size_t)col, {71.0, 19.0});
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            if ((uplo == 'L' && row >= col) || (uplo == 'U' && row <= col)) {
                std::complex<double> value = row == col
                    ? std::complex<double>(5.0 - row, complex_type(type) ? 0.15 * row : 0.0)
                    : std::complex<double>(0.01 * (row + col + 1),
                                           complex_type(type) ? 0.003 * (row - col) : 0.0);
                store(type, a, (size_t)row + (size_t)col * lda, value);
            }
        }
    }
}

template <typename T>
static int run_case(const scalar_case &scalar, char uplo, bool forced,
                    bool pivoted)
{
    enum { N = 4, LDA = 6 };
    const size_t matrix_bytes = (size_t)LDA * N * scalar.width;
    void *input = std::malloc(matrix_bytes);
    void *reference = std::malloc(matrix_bytes);
    void *native = std::malloc(matrix_bytes);
    int32_t *reference_ipiv = pivoted ? (int32_t *)std::calloc(N, sizeof(int32_t)) : nullptr;
    int32_t *native_ipiv = pivoted ? (int32_t *)std::calloc(N, sizeof(int32_t)) : nullptr;
    const auto execute = [&]() -> int {
    if (!input || !reference || !native ||
        (pivoted && (!reference_ipiv || !native_ipiv))) {
        std::fprintf(stderr, "FAIL %s: allocation failed\n", scalar.name);
        return 1;
    }
    if (forced)
        make_forced_matrix(scalar.type, uplo, input, LDA, N);
    else
        make_one_by_one_matrix(scalar.type, uplo, input, LDA, N);
    std::memcpy(reference, input, matrix_bytes);
    std::memcpy(native, input, matrix_bytes);
    int reference_info = -1;
    if (nvk_cusolver_sytrf_host_factor(scalar.type, uplo, N, reference, LDA,
                                       reference_ipiv, &reference_info) != 0) {
        std::fprintf(stderr, "FAIL %s %c: CPU factor oracle failed\n", scalar.name, uplo);
        return 1;
    }
    nvk_cusolver_sytrf_params params = {
        .a = (uintptr_t)native,
        .ipiv = (uintptr_t)native_ipiv,
        .info = 0,
        .n = N,
        .lda = LDA,
        .upper = uplo == 'U',
        .pivoted = pivoted,
    };
    const int native_info = sytrf_compute<T>(params);
    if (native_info != reference_info) {
        std::fprintf(stderr, "FAIL %s %c: info %d != oracle %d\n",
                     scalar.name, uplo, native_info, reference_info);
        return 1;
    }
    if (pivoted) {
        bool has_pair = false;
        bool has_permutation = false;
        for (int i = 0; i < N; ++i) {
            if (native_ipiv[i] != reference_ipiv[i]) {
                std::fprintf(stderr,
                    "FAIL %s %c: ipiv[%d]=%d != oracle %d\n", scalar.name,
                    uplo, i, native_ipiv[i], reference_ipiv[i]);
                return 1;
            }
            if (i + 1 < N && native_ipiv[i] < 0 &&
                native_ipiv[i] == native_ipiv[i + 1]) {
                has_pair = true;
                has_permutation |= uplo == 'L'
                    ? -native_ipiv[i] > i + 2
                    : -native_ipiv[i] < i;
            }
        }
        if (forced && (!has_pair || !has_permutation)) {
            std::fprintf(stderr,
                "FAIL %s %c: expected permuting signed 2x2 pivot\n",
                scalar.name, uplo);
            return 1;
        }
        if (!forced && has_pair) {
            std::fprintf(stderr, "FAIL %s %c: unexpected 2x2 pivot\n",
                         scalar.name, uplo);
            return 1;
        }
    }
    for (int col = 0; col < N; ++col) {
        for (int row = 0; row < N; ++row) {
            if ((uplo == 'L' && row < col) || (uplo == 'U' && row > col))
                continue;
            const size_t at = (size_t)row + (size_t)col * LDA;
            const std::complex<double> got = load(scalar.type, native, at);
            const std::complex<double> expected = load(scalar.type, reference, at);
            const double tolerance = scalar.tolerance * (1.0 + std::abs(expected));
            if (std::abs(got - expected) > tolerance) {
                std::fprintf(stderr,
                    "FAIL %s %c: factor(%d,%d) got=(%.9g,%.9g) expected=(%.9g,%.9g)\n",
                    scalar.name, uplo, row, col, got.real(), got.imag(),
                    expected.real(), expected.imag());
                return 1;
            }
        }
    }

    std::printf("PASS host SYTRF kernel oracle %s %c %s pivot=%d\n",
                scalar.name, uplo, forced ? "2x2" : "1x1",
                pivoted ? 1 : 0);
    return 0;
    };
    const int result = execute();
    std::free(native_ipiv);
    std::free(reference_ipiv);
    std::free(native);
    std::free(reference);
    std::free(input);
    return result;
}

template <typename T>
static int run_type(const scalar_case &scalar)
{
    int failures = 0;
    for (char uplo : {'L', 'U'}) {
        failures += run_case<T>(scalar, uplo, true, true);
        failures += run_case<T>(scalar, uplo, false, true);
        failures += run_case<T>(scalar, uplo, false, false);
    }
    return failures;
}

int main()
{
    int failures = 0;
    failures += run_type<float>(scalar_cases[0]);
    failures += run_type<double>(scalar_cases[1]);
    failures += run_type<sytrf_complex32>(scalar_cases[2]);
    failures += run_type<sytrf_complex64>(scalar_cases[3]);
    if (failures) return 1;
    puts("PASS host SYTRF S/D/C/Z, upper/lower, 1x1/2x2 and complex transpose");
    return 0;
}
