#include <cuda_runtime_api.h>
#include <cufft.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { kGuard = 4 };
static const double kDoubleGuard = 98765.25;
static const cufftDoubleComplex kComplexGuard = {98765.25, -12345.5};

static int near_double(double actual, double expected)
{
    const double difference = fabs(actual - expected);
    return isfinite(actual) &&
           difference <= 2.0e-10 + 2.0e-10 * fabs(expected);
}

static cufftDoubleComplex sample_complex(size_t index, int batch)
{
    const int real = (int)((index * 5u + (size_t)batch * 3u + 1u) % 19u) - 9;
    const int imaginary =
        (int)((index * 13u + (size_t)batch * 7u + 4u) % 17u) - 8;
    cufftDoubleComplex value = {(double)real * 0.125,
                                (double)imaginary * 0.0625};
    return value;
}

static double sample_real(size_t index, int batch)
{
    const int value = (int)((index * 7u + (size_t)batch * 11u + 3u) % 23u) - 11;
    return (double)value * 0.125;
}

static void reference_z2z(const cufftDoubleComplex *input,
                          cufftDoubleComplex *output,
                          int length,
                          int batch_count,
                          int direction)
{
    const double two_pi = 6.283185307179586476925286766559;
    const double sign = direction == CUFFT_FORWARD ? -1.0 : 1.0;
    for (int batch = 0; batch < batch_count; ++batch) {
        const size_t base = (size_t)batch * (size_t)length;
        for (int frequency = 0; frequency < length; ++frequency) {
            double real = 0.0;
            double imaginary = 0.0;
            for (int index = 0; index < length; ++index) {
                const double angle = sign * two_pi * (double)frequency *
                                     (double)index / (double)length;
                const double cosine = cos(angle);
                const double sine = sin(angle);
                const cufftDoubleComplex value = input[base + (size_t)index];
                real += value.x * cosine - value.y * sine;
                imaginary += value.x * sine + value.y * cosine;
            }
            output[base + (size_t)frequency] = (cufftDoubleComplex){real,
                                                                     imaginary};
        }
    }
}

static void reference_d2z(const cufftDoubleReal *input,
                          cufftDoubleComplex *output,
                          int length,
                          int batch_count)
{
    const double two_pi = 6.283185307179586476925286766559;
    const int half_length = length / 2 + 1;
    for (int batch = 0; batch < batch_count; ++batch) {
        const size_t base = (size_t)batch * (size_t)length;
        for (int frequency = 0; frequency < half_length; ++frequency) {
            double real = 0.0;
            double imaginary = 0.0;
            for (int index = 0; index < length; ++index) {
                const double angle = -two_pi * (double)frequency *
                                     (double)index / (double)length;
                real += input[base + (size_t)index] * cos(angle);
                imaginary += input[base + (size_t)index] * sin(angle);
            }
            output[(size_t)batch * (size_t)half_length +
                   (size_t)frequency] =
                (cufftDoubleComplex){real, imaginary};
        }
    }
}

static int check_complex(const cufftDoubleComplex *actual,
                         const cufftDoubleComplex *expected,
                         size_t count,
                         const char *name)
{
    for (size_t index = 0; index < count; ++index) {
        if (!near_double(actual[index].x, expected[index].x) ||
            !near_double(actual[index].y, expected[index].y)) {
            fprintf(stderr,
                    "%s mismatch at %zu: expected (%.17g,%.17g), got (%.17g,%.17g)\n",
                    name, index, expected[index].x, expected[index].y,
                    actual[index].x, actual[index].y);
            return 0;
        }
    }
    return 1;
}

static int check_real(const cufftDoubleReal *actual,
                      const cufftDoubleReal *expected,
                      size_t count,
                      const char *name)
{
    for (size_t index = 0; index < count; ++index) {
        if (!near_double(actual[index], expected[index])) {
            fprintf(stderr,
                    "%s mismatch at %zu: expected %.17g, got %.17g\n",
                    name, index, expected[index], actual[index]);
            return 0;
        }
    }
    return 1;
}

static int complex_guards_intact(const cufftDoubleComplex *storage,
                                 size_t total,
                                 const char *name)
{
    for (size_t index = 0; index < kGuard; ++index) {
        const size_t tail = total - kGuard + index;
        if (storage[index].x != kComplexGuard.x ||
            storage[index].y != kComplexGuard.y ||
            storage[tail].x != kComplexGuard.x ||
            storage[tail].y != kComplexGuard.y) {
            fprintf(stderr, "%s complex guard changed\n", name);
            return 0;
        }
    }
    return 1;
}

static int real_guards_intact(const cufftDoubleReal *storage,
                              size_t total,
                              const char *name)
{
    for (size_t index = 0; index < kGuard; ++index) {
        const size_t tail = total - kGuard + index;
        if (storage[index] != kDoubleGuard || storage[tail] != kDoubleGuard) {
            fprintf(stderr, "%s real guard changed\n", name);
            return 0;
        }
    }
    return 1;
}

static int run_z2z(int length, int batch_count, int in_place)
{
    int passed = 0;
    const size_t count = (size_t)length * (size_t)batch_count;
    const size_t total = count + 2u * kGuard;
    cufftDoubleComplex *input = calloc(count, sizeof(*input));
    cufftDoubleComplex *expected = calloc(count, sizeof(*expected));
    cufftDoubleComplex *actual = calloc(count, sizeof(*actual));
    cufftDoubleComplex *storage = malloc(total * sizeof(*storage));
    cufftDoubleComplex *device_input = NULL;
    cufftDoubleComplex *device_output = NULL;
    cufftHandle plan = 0;
    if (!input || !expected || !actual || !storage)
        goto cleanup;

    for (int batch = 0; batch < batch_count; ++batch)
        for (int index = 0; index < length; ++index)
            input[(size_t)batch * (size_t)length + (size_t)index] =
                sample_complex((size_t)index, batch);
    reference_z2z(input, expected, length, batch_count, CUFFT_FORWARD);

    for (size_t index = 0; index < total; ++index)
        storage[index] = kComplexGuard;
    if (in_place) {
        if (cudaMalloc((void **)&device_input, total * sizeof(*storage)) !=
            cudaSuccess)
            goto cleanup;
        device_output = device_input;
        for (size_t index = 0; index < count; ++index)
            storage[kGuard + index] = input[index];
        if (cudaMemcpy(device_input, storage, total * sizeof(*storage),
                       cudaMemcpyHostToDevice) != cudaSuccess)
            goto cleanup;
        device_input += kGuard;
        device_output += kGuard;
    } else {
        if (cudaMalloc((void **)&device_input, count * sizeof(*input)) !=
                cudaSuccess ||
            cudaMalloc((void **)&device_output, total * sizeof(*storage)) !=
                cudaSuccess)
            goto cleanup;
        for (size_t index = 0; index < count; ++index)
            storage[kGuard + index] = kComplexGuard;
        if (cudaMemcpy(device_input, input, count * sizeof(*input),
                       cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(device_output, storage, total * sizeof(*storage),
                       cudaMemcpyHostToDevice) != cudaSuccess)
            goto cleanup;
        device_output += kGuard;
    }

    if (cufftPlan1d(&plan, length, CUFFT_Z2Z, batch_count) != CUFFT_SUCCESS ||
        cufftExecZ2Z(plan, device_input, device_output, CUFFT_FORWARD) !=
            CUFFT_SUCCESS ||
        cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(actual, device_output, count * sizeof(*actual),
                   cudaMemcpyDeviceToHost) != cudaSuccess ||
        !check_complex(actual, expected, count, "Z2Z forward"))
        goto cleanup;

    if (cufftExecZ2Z(plan, device_output, device_input, CUFFT_INVERSE) !=
            CUFFT_SUCCESS ||
        cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(actual, device_input, count * sizeof(*actual),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
        goto cleanup;
    for (size_t index = 0; index < count; ++index) {
        expected[index].x = input[index].x * (double)length;
        expected[index].y = input[index].y * (double)length;
    }
    if (!check_complex(actual, expected, count, "Z2Z unnormalized inverse"))
        goto cleanup;

    if (in_place) {
        if (cudaMemcpy(storage, device_input - kGuard,
                       total * sizeof(*storage), cudaMemcpyDeviceToHost) !=
                cudaSuccess ||
            !complex_guards_intact(storage, total, "in-place Z2Z"))
            goto cleanup;
    } else {
        if (cudaMemcpy(storage, device_output - kGuard,
                       total * sizeof(*storage), cudaMemcpyDeviceToHost) !=
                cudaSuccess ||
            !complex_guards_intact(storage, total, "out-of-place Z2Z"))
            goto cleanup;
    }
    printf("PASS Z2Z n=%d batch=%d in_place=%d\n", length, batch_count,
           in_place);
    passed = 1;

cleanup:
    if (plan)
        (void)cufftDestroy(plan);
    if (device_input)
        (void)cudaFree(in_place ? device_input - kGuard : device_input);
    if (device_output && !in_place)
        (void)cudaFree(device_output - kGuard);
    free(input);
    free(expected);
    free(actual);
    free(storage);
    return passed;
}

static int run_d2z_z2d(int length, int batch_count, int in_place)
{
    int passed = 0;
    const int half_length = length / 2 + 1;
    const size_t real_count = (size_t)length * (size_t)batch_count;
    const size_t spectrum_count = (size_t)half_length * (size_t)batch_count;
    const size_t padded_count = (size_t)(2 * half_length) *
                                (size_t)batch_count;
    const size_t real_total =
        (in_place ? padded_count : real_count) + 2u * kGuard;
    const size_t spectrum_total = spectrum_count + 2u * kGuard;
    cufftDoubleReal *input = calloc(real_count, sizeof(*input));
    cufftDoubleReal *expected_inverse = calloc(real_count,
                                               sizeof(*expected_inverse));
    cufftDoubleReal *actual_inverse = calloc(real_count,
                                             sizeof(*actual_inverse));
    cufftDoubleComplex *expected_spectrum =
        calloc(spectrum_count, sizeof(*expected_spectrum));
    cufftDoubleComplex *actual_spectrum =
        calloc(spectrum_count, sizeof(*actual_spectrum));
    cufftDoubleReal *real_storage = malloc(real_total * sizeof(*real_storage));
    cufftDoubleComplex *spectrum_storage =
        malloc(spectrum_total * sizeof(*spectrum_storage));
    cufftDoubleReal *device_real = NULL;
    cufftDoubleComplex *device_spectrum = NULL;
    cufftHandle forward_plan = 0;
    cufftHandle inverse_plan = 0;
    if (!input || !expected_inverse || !actual_inverse ||
        !expected_spectrum || !actual_spectrum || !real_storage ||
        !spectrum_storage)
        goto cleanup;

    for (int batch = 0; batch < batch_count; ++batch) {
        for (int index = 0; index < length; ++index) {
            const size_t offset = (size_t)batch * (size_t)length +
                                  (size_t)index;
            input[offset] = sample_real((size_t)index, batch);
            expected_inverse[offset] = input[offset] * (double)length;
        }
    }
    reference_d2z(input, expected_spectrum, length, batch_count);

    for (size_t index = 0; index < real_total; ++index)
        real_storage[index] = kDoubleGuard;
    for (size_t index = 0; index < spectrum_total; ++index)
        spectrum_storage[index] = kComplexGuard;
    if (in_place) {
        for (int batch = 0; batch < batch_count; ++batch)
            for (int index = 0; index < length; ++index)
                real_storage[kGuard + (size_t)batch * (size_t)(2 * half_length) +
                             (size_t)index] =
                    input[(size_t)batch * (size_t)length + (size_t)index];
        if (cudaMalloc((void **)&device_real,
                       real_total * sizeof(*real_storage)) != cudaSuccess ||
            cudaMemcpy(device_real, real_storage,
                       real_total * sizeof(*real_storage),
                       cudaMemcpyHostToDevice) != cudaSuccess)
            goto cleanup;
        device_real += kGuard;
        device_spectrum = (cufftDoubleComplex *)device_real;
    } else {
        for (size_t index = 0; index < real_count; ++index)
            real_storage[kGuard + index] = input[index];
        if (cudaMalloc((void **)&device_real, real_total * sizeof(*input)) !=
                cudaSuccess ||
            cudaMalloc((void **)&device_spectrum,
                       spectrum_total * sizeof(*spectrum_storage)) !=
                cudaSuccess ||
            cudaMemcpy(device_real, real_storage,
                       real_total * sizeof(*real_storage),
                       cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(device_spectrum, spectrum_storage,
                       spectrum_total * sizeof(*spectrum_storage),
                       cudaMemcpyHostToDevice) != cudaSuccess)
            goto cleanup;
        device_real += kGuard;
        device_spectrum += kGuard;
    }

    if (cufftPlan1d(&forward_plan, length, CUFFT_D2Z, batch_count) !=
            CUFFT_SUCCESS ||
        cufftPlan1d(&inverse_plan, length, CUFFT_Z2D, batch_count) !=
            CUFFT_SUCCESS ||
        cufftExecD2Z(forward_plan, device_real, device_spectrum) !=
            CUFFT_SUCCESS ||
        cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(actual_spectrum, device_spectrum,
                   spectrum_count * sizeof(*actual_spectrum),
                   cudaMemcpyDeviceToHost) != cudaSuccess ||
        !check_complex(actual_spectrum, expected_spectrum, spectrum_count,
                       "D2Z forward"))
        goto cleanup;

    if (cufftExecZ2D(inverse_plan, device_spectrum, device_real) !=
            CUFFT_SUCCESS ||
        cudaDeviceSynchronize() != cudaSuccess)
        goto cleanup;
    if (in_place) {
        if (cudaMemcpy(real_storage, device_real - kGuard,
                       real_total * sizeof(*real_storage),
                       cudaMemcpyDeviceToHost) != cudaSuccess)
            goto cleanup;
        for (int batch = 0; batch < batch_count; ++batch)
            for (int index = 0; index < length; ++index)
                actual_inverse[(size_t)batch * (size_t)length +
                               (size_t)index] =
                    real_storage[kGuard + (size_t)batch *
                                     (size_t)(2 * half_length) +
                                 (size_t)index];
        if (!real_guards_intact(real_storage, real_total,
                                "in-place D2Z/Z2D"))
            goto cleanup;
    } else {
        if (cudaMemcpy(real_storage, device_real - kGuard,
                       real_total * sizeof(*real_storage),
                       cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(spectrum_storage, device_spectrum - kGuard,
                       spectrum_total * sizeof(*spectrum_storage),
                       cudaMemcpyDeviceToHost) != cudaSuccess ||
            !real_guards_intact(real_storage, real_total,
                                "out-of-place D2Z/Z2D") ||
            !complex_guards_intact(spectrum_storage, spectrum_total,
                                   "out-of-place D2Z/Z2D"))
            goto cleanup;
        for (size_t index = 0; index < real_count; ++index)
            actual_inverse[index] = real_storage[kGuard + index];
    }
    if (!check_real(actual_inverse, expected_inverse, real_count,
                    "Z2D unnormalized inverse"))
        goto cleanup;

    printf("PASS D2Z/Z2D n=%d batch=%d in_place=%d\n", length, batch_count,
           in_place);
    passed = 1;

cleanup:
    if (inverse_plan)
        (void)cufftDestroy(inverse_plan);
    if (forward_plan)
        (void)cufftDestroy(forward_plan);
    if (device_real)
        (void)cudaFree(in_place ? device_real - kGuard : device_real);
    if (device_spectrum && !in_place)
        (void)cudaFree(device_spectrum - kGuard);
    free(input);
    free(expected_inverse);
    free(actual_inverse);
    free(expected_spectrum);
    free(actual_spectrum);
    free(real_storage);
    free(spectrum_storage);
    return passed;
}

int main(void)
{
    if (!run_z2z(7, 2, 0) || !run_z2z(16, 2, 1) ||
        !run_d2z_z2d(7, 2, 0) || !run_d2z_z2d(7, 2, 1) ||
        !run_d2z_z2d(8, 2, 0) || !run_d2z_z2d(8, 2, 1))
        return EXIT_FAILURE;
    puts("PASS double-precision cuFFT Z2Z, D2Z and Z2D regressions");
    return EXIT_SUCCESS;
}
