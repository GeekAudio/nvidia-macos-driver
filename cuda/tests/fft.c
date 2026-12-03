#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cufft.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kGuard = 4 };
static const float kRealGuard = 98765.25f;
static const cufftComplex kComplexGuard = {98765.25f, -12345.5f};

static int check_cuda(cudaError_t result, const char *operation)
{
    if (result == cudaSuccess)
        return 1;
    fprintf(stderr, "%s failed: %s (%d)\n", operation,
            cudaGetErrorString(result), (int)result);
    return 0;
}

static int check_cufft(cufftResult result, const char *operation)
{
    if (result == CUFFT_SUCCESS)
        return 1;
    fprintf(stderr, "%s failed: cuFFT status %d\n", operation, (int)result);
    return 0;
}

#define CUDA_TRY(call) do { if (!check_cuda((call), #call)) goto cleanup; } while (0)
#define CUFFT_TRY(call) do { if (!check_cufft((call), #call)) goto cleanup; } while (0)

static float sample_real(size_t index, int batch)
{
    int value = (int)((index * 7u + (size_t)batch * 11u + 3u) % 23u) - 11;
    return (float)value * 0.125f;
}

static cufftComplex sample_complex(size_t index, int batch)
{
    int real = (int)((index * 5u + (size_t)batch * 3u + 1u) % 19u) - 9;
    int imaginary = (int)((index * 13u + (size_t)batch * 7u + 4u) % 17u) - 8;
    cufftComplex value = {(float)real * 0.125f, (float)imaginary * 0.0625f};
    return value;
}

static void reference_dft(const cufftComplex *input,
                          cufftComplex *output,
                          int length,
                          int direction)
{
    const double sign = direction == CUFFT_FORWARD ? -1.0 : 1.0;
    const double two_pi = 6.283185307179586476925286766559;
    for (int frequency = 0; frequency < length; ++frequency) {
        double real = 0.0;
        double imaginary = 0.0;
        for (int index = 0; index < length; ++index) {
            double angle = sign * two_pi * (double)frequency * (double)index /
                           (double)length;
            double cosine = cos(angle);
            double sine = sin(angle);
            real += (double)input[index].x * cosine -
                    (double)input[index].y * sine;
            imaginary += (double)input[index].x * sine +
                         (double)input[index].y * cosine;
        }
        output[frequency].x = (float)real;
        output[frequency].y = (float)imaginary;
    }
}

static void reference_real_dft(const cufftReal *input,
                               cufftComplex *output,
                               int length)
{
    const int spectrum_length = length / 2 + 1;
    const double two_pi = 6.283185307179586476925286766559;
    for (int frequency = 0; frequency < spectrum_length; ++frequency) {
        double real = 0.0;
        double imaginary = 0.0;
        for (int index = 0; index < length; ++index) {
            double angle = -two_pi * (double)frequency * (double)index /
                           (double)length;
            real += (double)input[index] * cos(angle);
            imaginary += (double)input[index] * sin(angle);
        }
        output[frequency].x = (float)real;
        output[frequency].y = (float)imaginary;
    }
}

static int close_float(float actual, float expected)
{
    float difference = fabsf(actual - expected);
    float tolerance = 4.0e-4f + 4.0e-4f * fabsf(expected);
    return isfinite(actual) && difference <= tolerance;
}

static int check_complex_values(const cufftComplex *actual,
                               const cufftComplex *expected,
                               size_t count,
                               const char *name)
{
    for (size_t index = 0; index < count; ++index) {
        if (!close_float(actual[index].x, expected[index].x) ||
            !close_float(actual[index].y, expected[index].y)) {
            fprintf(stderr,
                    "%s mismatch at %zu: expected (%g,%g), got (%g,%g)\n",
                    name, index, expected[index].x, expected[index].y,
                    actual[index].x, actual[index].y);
            return 0;
        }
    }
    return 1;
}

static int check_real_values(const cufftReal *actual,
                             const cufftReal *expected,
                             size_t count,
                             const char *name)
{
    for (size_t index = 0; index < count; ++index) {
        if (!close_float(actual[index], expected[index])) {
            fprintf(stderr, "%s mismatch at %zu: expected %g, got %g\n",
                    name, index, expected[index], actual[index]);
            return 0;
        }
    }
    return 1;
}

static int check_complex_guards(const cufftComplex *storage,
                                size_t total,
                                const char *name)
{
    for (size_t index = 0; index < kGuard; ++index) {
        size_t tail = total - kGuard + index;
        if (storage[index].x != kComplexGuard.x ||
            storage[index].y != kComplexGuard.y ||
            storage[tail].x != kComplexGuard.x ||
            storage[tail].y != kComplexGuard.y) {
            fprintf(stderr, "%s complex guard changed at %zu or %zu\n",
                    name, index, tail);
            return 0;
        }
    }
    return 1;
}

static int check_real_guards(const cufftReal *storage,
                             size_t total,
                             const char *name)
{
    for (size_t index = 0; index < kGuard; ++index) {
        size_t tail = total - kGuard + index;
        if (storage[index] != kRealGuard || storage[tail] != kRealGuard) {
            fprintf(stderr, "%s real guard changed at %zu or %zu\n",
                    name, index, tail);
            return 0;
        }
    }
    return 1;
}

static int test_c2c(int length, int batch, cudaStream_t stream)
{
    int passed = 0;
    const size_t elements = (size_t)length * (size_t)batch;
    const size_t total = elements + 2u * kGuard;
    cufftComplex *input = NULL, *spectrum = NULL, *inverse = NULL;
    cufftComplex *device_input = NULL, *device_spectrum = NULL, *device_inverse = NULL;
    cufftComplex *expected = NULL, *expected_inverse = NULL;
    cufftHandle plan = 0;
    input = malloc(total * sizeof(*input));
    spectrum = malloc(total * sizeof(*spectrum));
    inverse = malloc(total * sizeof(*inverse));
    expected = malloc(elements * sizeof(*expected));
    expected_inverse = malloc(elements * sizeof(*expected_inverse));
    if (!input || !spectrum || !inverse || !expected || !expected_inverse) {
        fprintf(stderr, "C2C host allocation failed\n");
        goto cleanup;
    }
    for (size_t index = 0; index < total; ++index) {
        input[index] = kComplexGuard;
        spectrum[index] = kComplexGuard;
        inverse[index] = kComplexGuard;
    }
    for (int batch_index = 0; batch_index < batch; ++batch_index) {
        size_t offset = kGuard + (size_t)batch_index * (size_t)length;
        cufftComplex reference[512];
        for (int index = 0; index < length; ++index)
            input[offset + (size_t)index] =
                sample_complex((size_t)index, batch_index);
        reference_dft(input + offset, reference, length, CUFFT_FORWARD);
        memcpy(expected + (size_t)batch_index * (size_t)length,
               reference, (size_t)length * sizeof(*reference));
    }

    CUDA_TRY(cudaMalloc((void **)&device_input, total * sizeof(*input)));
    CUDA_TRY(cudaMalloc((void **)&device_spectrum, total * sizeof(*spectrum)));
    CUDA_TRY(cudaMalloc((void **)&device_inverse, total * sizeof(*inverse)));
    CUDA_TRY(cudaMemcpy(device_input, input, total * sizeof(*input),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_spectrum, spectrum, total * sizeof(*spectrum),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_inverse, inverse, total * sizeof(*inverse),
                        cudaMemcpyHostToDevice));
    CUFFT_TRY(cufftPlan1d(&plan, length, CUFFT_C2C, batch));
    CUFFT_TRY(cufftSetStream(plan, stream));
    cufftResult invalid = cufftExecC2C(plan, NULL, device_spectrum + kGuard,
                                       CUFFT_FORWARD);
    if (invalid != CUFFT_INVALID_VALUE) {
        fprintf(stderr, "C2C null input returned %d, expected INVALID_VALUE\n",
                (int)invalid);
        goto cleanup;
    }
    invalid = cufftExecC2C(plan, device_input + kGuard, NULL, CUFFT_FORWARD);
    if (invalid != CUFFT_INVALID_VALUE) {
        fprintf(stderr, "C2C null output returned %d, expected INVALID_VALUE\n",
                (int)invalid);
        goto cleanup;
    }
    invalid = cufftExecR2C(plan, (cufftReal *)(device_input + kGuard),
                           device_spectrum + kGuard);
    if (invalid != CUFFT_INVALID_TYPE) {
        fprintf(stderr, "C2C plan accepted R2C execution, status %d\n",
                (int)invalid);
        goto cleanup;
    }
    invalid = cufftSetStream(plan, (cudaStream_t)(uintptr_t)0x1234u);
    if (invalid != CUFFT_INVALID_VALUE) {
        fprintf(stderr, "invalid stream returned %d, expected INVALID_VALUE\n",
                (int)invalid);
        goto cleanup;
    }
    CUFFT_TRY(cufftExecC2C(plan, device_input + kGuard,
                           device_spectrum + kGuard, CUFFT_FORWARD));
    CUDA_TRY(cudaStreamSynchronize(stream));
    CUDA_TRY(cudaMemcpy(spectrum, device_spectrum, total * sizeof(*spectrum),
                        cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(input, device_input, total * sizeof(*input),
                        cudaMemcpyDeviceToHost));
    if (!check_complex_values(spectrum + kGuard, expected, elements,
                              "C2C forward") ||
        !check_complex_guards(spectrum, total, "C2C output") ||
        !check_complex_guards(input, total, "C2C input"))
        goto cleanup;

    CUFFT_TRY(cufftExecC2C(plan, device_spectrum + kGuard,
                           device_inverse + kGuard, CUFFT_INVERSE));
    CUDA_TRY(cudaStreamSynchronize(stream));
    CUDA_TRY(cudaMemcpy(inverse, device_inverse, total * sizeof(*inverse),
                        cudaMemcpyDeviceToHost));
    for (size_t index = 0; index < elements; ++index) {
        size_t batch_index = index / (size_t)length;
        size_t within_batch = index % (size_t)length;
        const cufftComplex original = sample_complex(within_batch,
                                                      (int)batch_index);
        expected_inverse[index].x = original.x * (float)length;
        expected_inverse[index].y = original.y * (float)length;
    }
    if (!check_complex_values(inverse + kGuard, expected_inverse, elements,
                              "C2C inverse") ||
        !check_complex_guards(inverse, total, "C2C inverse output"))
        goto cleanup;

    printf("PASS C2C n=%d batch=%d forward, unnormalized inverse, interior pointers, guards\n",
           length, batch);
    passed = 1;

cleanup:
    if (plan) (void)cufftDestroy(plan);
    if (device_inverse) (void)cudaFree(device_inverse);
    if (device_spectrum) (void)cudaFree(device_spectrum);
    if (device_input) (void)cudaFree(device_input);
    free(expected_inverse);
    free(expected);
    free(inverse);
    free(spectrum);
    free(input);
    return passed;
}

static int test_c2c_in_place(int length, int batch, cudaStream_t stream)
{
    int passed = 0;
    const size_t elements = (size_t)length * (size_t)batch;
    const size_t total = elements + 2u * kGuard;
    cufftComplex *storage = NULL, *device_storage = NULL;
    cufftComplex *expected_spectrum = NULL, *expected_inverse = NULL;
    cufftHandle plan = 0;
    storage = malloc(total * sizeof(*storage));
    expected_spectrum = malloc(elements * sizeof(*expected_spectrum));
    expected_inverse = malloc(elements * sizeof(*expected_inverse));
    if (!storage || !expected_spectrum || !expected_inverse) {
        fprintf(stderr, "in-place C2C host allocation failed\n");
        goto cleanup;
    }
    for (size_t index = 0; index < total; ++index)
        storage[index] = kComplexGuard;
    for (int batch_index = 0; batch_index < batch; ++batch_index) {
        const size_t offset = kGuard + (size_t)batch_index * (size_t)length;
        const size_t expected_offset = (size_t)batch_index * (size_t)length;
        cufftComplex reference[512];
        for (int index = 0; index < length; ++index)
            storage[offset + (size_t)index] =
                sample_complex((size_t)index, batch_index);
        reference_dft(storage + offset, reference, length, CUFFT_FORWARD);
        memcpy(expected_spectrum + expected_offset, reference,
               (size_t)length * sizeof(*reference));
        for (int index = 0; index < length; ++index) {
            expected_inverse[expected_offset + (size_t)index].x =
                storage[offset + (size_t)index].x * (float)length;
            expected_inverse[expected_offset + (size_t)index].y =
                storage[offset + (size_t)index].y * (float)length;
        }
    }
    CUDA_TRY(cudaMalloc((void **)&device_storage, total * sizeof(*storage)));
    CUDA_TRY(cudaMemcpy(device_storage, storage, total * sizeof(*storage),
                        cudaMemcpyHostToDevice));
    CUFFT_TRY(cufftPlan1d(&plan, length, CUFFT_C2C, batch));
    CUFFT_TRY(cufftSetStream(plan, stream));
    cufftComplex *data = device_storage + kGuard;
    CUFFT_TRY(cufftExecC2C(plan, data, data, CUFFT_FORWARD));
    CUDA_TRY(cudaStreamSynchronize(stream));
    CUDA_TRY(cudaMemcpy(storage, device_storage, total * sizeof(*storage),
                        cudaMemcpyDeviceToHost));
    if (!check_complex_values(storage + kGuard, expected_spectrum, elements,
                              "in-place C2C forward") ||
        !check_complex_guards(storage, total, "in-place C2C forward"))
        goto cleanup;
    CUFFT_TRY(cufftExecC2C(plan, data, data, CUFFT_INVERSE));
    CUDA_TRY(cudaStreamSynchronize(stream));
    CUDA_TRY(cudaMemcpy(storage, device_storage, total * sizeof(*storage),
                        cudaMemcpyDeviceToHost));
    if (!check_complex_values(storage + kGuard, expected_inverse, elements,
                              "in-place C2C unnormalized inverse") ||
        !check_complex_guards(storage, total, "in-place C2C inverse"))
        goto cleanup;
    printf("PASS in-place C2C n=%d batch=%d forward, unnormalized inverse, guards\n",
           length, batch);
    passed = 1;

cleanup:
    if (plan) (void)cufftDestroy(plan);
    if (device_storage) (void)cudaFree(device_storage);
    free(expected_inverse);
    free(expected_spectrum);
    free(storage);
    return passed;
}

static int test_c2c_large_impulse(cudaStream_t stream)
{
    const int length = 65536;
    const size_t elements = (size_t)length;
    const size_t total = elements + 2u * kGuard;
    float max_forward_error = 0, max_inverse_error = 0;
    int passed = 0;
    cufftComplex *input = NULL, *spectrum = NULL, *inverse = NULL;
    cufftComplex *device_input = NULL, *device_spectrum = NULL;
    cufftComplex *device_inverse = NULL;
    cufftHandle plan = 0;
    input = malloc(total * sizeof(*input));
    spectrum = malloc(total * sizeof(*spectrum));
    inverse = malloc(total * sizeof(*inverse));
    if (!input || !spectrum || !inverse) {
        fprintf(stderr, "large C2C host allocation failed\n");
        goto cleanup;
    }
    for (size_t index = 0; index < total; ++index) {
        input[index] = kComplexGuard;
        spectrum[index] = kComplexGuard;
        inverse[index] = kComplexGuard;
    }
    for (size_t index = 0; index < elements; ++index)
        input[kGuard + index] = (cufftComplex){0.0f, 0.0f};
    input[kGuard + 1u] = (cufftComplex){1.0f, 0.0f};

    CUDA_TRY(cudaMalloc((void **)&device_input, total * sizeof(*input)));
    CUDA_TRY(cudaMalloc((void **)&device_spectrum, total * sizeof(*spectrum)));
    CUDA_TRY(cudaMalloc((void **)&device_inverse, total * sizeof(*inverse)));
    CUDA_TRY(cudaMemcpy(device_input, input, total * sizeof(*input),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_spectrum, spectrum, total * sizeof(*spectrum),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_inverse, inverse, total * sizeof(*inverse),
                        cudaMemcpyHostToDevice));
    CUFFT_TRY(cufftPlan1d(&plan, length, CUFFT_C2C, 1));
    CUFFT_TRY(cufftSetStream(plan, stream));
    CUFFT_TRY(cufftExecC2C(plan, device_input + kGuard,
                           device_spectrum + kGuard, CUFFT_FORWARD));
    CUDA_TRY(cudaStreamSynchronize(stream));
    CUDA_TRY(cudaMemcpy(spectrum, device_spectrum,
                        total * sizeof(*spectrum), cudaMemcpyDeviceToHost));
    for (size_t frequency = 0; frequency < elements; ++frequency) {
        const double angle =
            -6.283185307179586476925286766559 * (double)frequency /
            (double)length;
        const float expected_real = (float)cos(angle);
        const float expected_imaginary = (float)sin(angle);
        const float error = fmaxf(fabsf(spectrum[kGuard + frequency].x - expected_real),
                                  fabsf(spectrum[kGuard + frequency].y - expected_imaginary));
        max_forward_error = fmaxf(max_forward_error, error);
        if (!isfinite(spectrum[kGuard + frequency].x) ||
            !isfinite(spectrum[kGuard + frequency].y) ||
            error > 0.002f) {
            fprintf(stderr,
                    "large C2C forward mismatch at %zu: expected (%g,%g), got (%g,%g)\n",
                    frequency, expected_real, expected_imaginary,
                    spectrum[kGuard + frequency].x,
                    spectrum[kGuard + frequency].y);
            goto cleanup;
        }
    }
    if (!check_complex_guards(spectrum, total, "large C2C output"))
        goto cleanup;
    CUDA_TRY(cudaMemcpy(input, device_input, total * sizeof(*input),
                        cudaMemcpyDeviceToHost));
    if (!check_complex_guards(input, total, "large C2C input"))
        goto cleanup;

    CUFFT_TRY(cufftExecC2C(plan, device_spectrum + kGuard,
                           device_inverse + kGuard, CUFFT_INVERSE));
    CUDA_TRY(cudaStreamSynchronize(stream));
    CUDA_TRY(cudaMemcpy(inverse, device_inverse,
                        total * sizeof(*inverse), cudaMemcpyDeviceToHost));
    for (size_t index = 0; index < elements; ++index) {
        const float expected_real = index == 1u ? (float)length : 0.0f;
        const float tolerance = index == 1u ? 16.0f : 0.05f;
        const float real_error = fabsf(inverse[kGuard + index].x - expected_real);
        const float imag_error = fabsf(inverse[kGuard + index].y);
        max_inverse_error = fmaxf(max_inverse_error, fmaxf(real_error, imag_error));
        if (!isfinite(inverse[kGuard + index].x) ||
            !isfinite(inverse[kGuard + index].y) ||
            real_error > tolerance || imag_error > 0.05f) {
            fprintf(stderr,
                    "large C2C inverse mismatch at %zu: expected (%g,0), got (%g,%g)\n",
                    index, expected_real, inverse[kGuard + index].x,
                    inverse[kGuard + index].y);
            goto cleanup;
        }
    }
    if (!check_complex_guards(inverse, total, "large C2C inverse output"))
        goto cleanup;
    printf("PASS C2C n=%d batch=1 shifted impulse, max absolute component errors "
           "forward %.9g, unnormalized inverse %.9g\n",
           length, max_forward_error, max_inverse_error);
    passed = 1;

cleanup:
    if (plan) (void)cufftDestroy(plan);
    if (device_inverse) (void)cudaFree(device_inverse);
    if (device_spectrum) (void)cudaFree(device_spectrum);
    if (device_input) (void)cudaFree(device_input);
    free(inverse);
    free(spectrum);
    free(input);
    return passed;
}

static int test_r2c_c2r_out_of_place(int length, int batch,
                                     cudaStream_t stream)
{
    int passed = 0;
    const int spectrum_length = length / 2 + 1;
    const size_t real_elements = (size_t)length * (size_t)batch;
    const size_t complex_elements = (size_t)spectrum_length * (size_t)batch;
    const size_t real_total = real_elements + 2u * kGuard;
    const size_t complex_total = complex_elements + 2u * kGuard;
    cufftReal *input = NULL, *inverse = NULL;
    cufftComplex *spectrum = NULL, *expected_spectrum = NULL;
    cufftReal *expected_inverse = NULL;
    cufftReal *device_input = NULL, *device_inverse = NULL;
    cufftComplex *device_spectrum = NULL;
    cufftHandle forward_plan = 0, inverse_plan = 0;
    input = malloc(real_total * sizeof(*input));
    inverse = malloc(real_total * sizeof(*inverse));
    spectrum = malloc(complex_total * sizeof(*spectrum));
    expected_spectrum = malloc(complex_elements * sizeof(*expected_spectrum));
    expected_inverse = malloc(real_elements * sizeof(*expected_inverse));
    if (!input || !inverse || !spectrum || !expected_spectrum ||
        !expected_inverse) {
        fprintf(stderr, "R2C/C2R host allocation failed\n");
        goto cleanup;
    }
    for (size_t index = 0; index < real_total; ++index) {
        input[index] = kRealGuard;
        inverse[index] = kRealGuard;
    }
    for (size_t index = 0; index < complex_total; ++index)
        spectrum[index] = kComplexGuard;
    for (int batch_index = 0; batch_index < batch; ++batch_index) {
        size_t real_offset = kGuard + (size_t)batch_index * (size_t)length;
        size_t complex_offset =
            (size_t)batch_index * (size_t)spectrum_length;
        for (int index = 0; index < length; ++index)
            input[real_offset + (size_t)index] =
                sample_real((size_t)index, batch_index);
        reference_real_dft(input + real_offset,
                           expected_spectrum + complex_offset, length);
        for (int index = 0; index < length; ++index)
            expected_inverse[real_offset - kGuard + (size_t)index] =
                input[real_offset + (size_t)index] * (float)length;
    }

    CUDA_TRY(cudaMalloc((void **)&device_input, real_total * sizeof(*input)));
    CUDA_TRY(cudaMalloc((void **)&device_inverse, real_total * sizeof(*inverse)));
    CUDA_TRY(cudaMalloc((void **)&device_spectrum,
                        complex_total * sizeof(*spectrum)));
    CUDA_TRY(cudaMemcpy(device_input, input, real_total * sizeof(*input),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_inverse, inverse, real_total * sizeof(*inverse),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_spectrum, spectrum,
                        complex_total * sizeof(*spectrum),
                        cudaMemcpyHostToDevice));
    CUFFT_TRY(cufftPlan1d(&forward_plan, length, CUFFT_R2C, batch));
    CUFFT_TRY(cufftPlan1d(&inverse_plan, length, CUFFT_C2R, batch));
    CUFFT_TRY(cufftSetStream(forward_plan, stream));
    CUFFT_TRY(cufftSetStream(inverse_plan, stream));
    cufftResult invalid = cufftExecR2C(forward_plan, NULL,
                                      device_spectrum + kGuard);
    if (invalid != CUFFT_INVALID_VALUE) {
        fprintf(stderr, "R2C null input returned %d, expected INVALID_VALUE\n",
                (int)invalid);
        goto cleanup;
    }
    invalid = cufftExecR2C(forward_plan, device_input + kGuard, NULL);
    if (invalid != CUFFT_INVALID_VALUE) {
        fprintf(stderr, "R2C null output returned %d, expected INVALID_VALUE\n",
                (int)invalid);
        goto cleanup;
    }
    invalid = cufftExecC2R(inverse_plan, NULL, device_inverse + kGuard);
    if (invalid != CUFFT_INVALID_VALUE) {
        fprintf(stderr, "C2R null input returned %d, expected INVALID_VALUE\n",
                (int)invalid);
        goto cleanup;
    }
    invalid = cufftExecC2R(inverse_plan, device_spectrum + kGuard, NULL);
    if (invalid != CUFFT_INVALID_VALUE) {
        fprintf(stderr, "C2R null output returned %d, expected INVALID_VALUE\n",
                (int)invalid);
        goto cleanup;
    }
    CUFFT_TRY(cufftExecR2C(forward_plan, device_input + kGuard,
                           device_spectrum + kGuard));
    CUDA_TRY(cudaStreamSynchronize(stream));
    CUDA_TRY(cudaMemcpy(spectrum, device_spectrum,
                        complex_total * sizeof(*spectrum),
                        cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(input, device_input, real_total * sizeof(*input),
                        cudaMemcpyDeviceToHost));
    if (!check_complex_values(spectrum + kGuard, expected_spectrum,
                              complex_elements, "R2C") ||
        !check_complex_guards(spectrum, complex_total, "R2C output") ||
        !check_real_guards(input, real_total, "R2C input"))
        goto cleanup;

    CUFFT_TRY(cufftExecC2R(inverse_plan, device_spectrum + kGuard,
                           device_inverse + kGuard));
    CUDA_TRY(cudaStreamSynchronize(stream));
    CUDA_TRY(cudaMemcpy(inverse, device_inverse,
                        real_total * sizeof(*inverse), cudaMemcpyDeviceToHost));
    if (!check_real_values(inverse + kGuard, expected_inverse, real_elements,
                           "C2R unnormalized inverse") ||
        !check_real_guards(inverse, real_total, "C2R output"))
        goto cleanup;

    printf("PASS out-of-place R2C/C2R n=%d batch=%d Hermitian spectrum, inverse scale, guards\n",
           length, batch);
    passed = 1;

cleanup:
    if (inverse_plan) (void)cufftDestroy(inverse_plan);
    if (forward_plan) (void)cufftDestroy(forward_plan);
    if (device_spectrum) (void)cudaFree(device_spectrum);
    if (device_inverse) (void)cudaFree(device_inverse);
    if (device_input) (void)cudaFree(device_input);
    free(expected_inverse);
    free(expected_spectrum);
    free(spectrum);
    free(inverse);
    free(input);
    return passed;
}

static int test_r2c_c2r_in_place(int length, int batch, cudaStream_t stream)
{
    int passed = 0;
    const int spectrum_length = length / 2 + 1;
    const size_t padded_real =
        2u * (size_t)spectrum_length * (size_t)batch;
    const size_t total = padded_real + 2u * kGuard;
    cufftReal *storage = NULL, *device_storage = NULL;
    cufftComplex *expected_spectrum = NULL;
    cufftReal *expected_inverse = NULL;
    cufftHandle forward_plan = 0, inverse_plan = 0;
    storage = malloc(total * sizeof(*storage));
    expected_spectrum =
        malloc((size_t)spectrum_length * (size_t)batch *
               sizeof(*expected_spectrum));
    expected_inverse = malloc((size_t)length * (size_t)batch *
                              sizeof(*expected_inverse));
    if (!storage || !expected_spectrum || !expected_inverse) {
        fprintf(stderr, "in-place host allocation failed\n");
        goto cleanup;
    }
    for (size_t index = 0; index < total; ++index)
        storage[index] = kRealGuard;
    for (int batch_index = 0; batch_index < batch; ++batch_index) {
        const size_t real_offset =
            kGuard + (size_t)batch_index * 2u * (size_t)spectrum_length;
        const size_t spectrum_offset =
            (size_t)batch_index * (size_t)spectrum_length;
        const size_t output_offset = (size_t)batch_index * (size_t)length;
        for (int index = 0; index < length; ++index)
            storage[real_offset + (size_t)index] =
                sample_real((size_t)index, batch_index);
        reference_real_dft(storage + real_offset,
                           expected_spectrum + spectrum_offset, length);
        for (int index = 0; index < length; ++index)
            expected_inverse[output_offset + (size_t)index] =
                storage[real_offset + (size_t)index] * (float)length;
    }
    CUDA_TRY(cudaMalloc((void **)&device_storage, total * sizeof(*storage)));
    CUDA_TRY(cudaMemcpy(device_storage, storage, total * sizeof(*storage),
                        cudaMemcpyHostToDevice));
    CUFFT_TRY(cufftPlan1d(&forward_plan, length, CUFFT_R2C, batch));
    CUFFT_TRY(cufftPlan1d(&inverse_plan, length, CUFFT_C2R, batch));
    CUFFT_TRY(cufftSetStream(forward_plan, stream));
    CUFFT_TRY(cufftSetStream(inverse_plan, stream));
    cufftReal *real_data = device_storage + kGuard;
    cufftComplex *complex_data = (cufftComplex *)real_data;
    CUFFT_TRY(cufftExecR2C(forward_plan, real_data, complex_data));
    CUDA_TRY(cudaStreamSynchronize(stream));
    CUDA_TRY(cudaMemcpy(storage, device_storage, total * sizeof(*storage),
                        cudaMemcpyDeviceToHost));
    if (!check_complex_values((const cufftComplex *)(storage + kGuard),
                              expected_spectrum,
                              (size_t)spectrum_length * (size_t)batch,
                              "in-place R2C") ||
        !check_real_guards(storage, total, "in-place R2C"))
        goto cleanup;

    /* Reinitialize the same padded allocation with a Hermitian half-spectrum.
     * The DC and, for even lengths, Nyquist coefficients must be real. */
    for (size_t index = 0; index < total; ++index)
        storage[index] = kRealGuard;
    for (int batch_index = 0; batch_index < batch; ++batch_index) {
        cufftComplex *host_complex_data =
            (cufftComplex *)(storage + kGuard +
                             (size_t)batch_index * 2u *
                                 (size_t)spectrum_length);
        const size_t spectrum_offset =
            (size_t)batch_index * (size_t)spectrum_length;
        for (int index = 0; index < spectrum_length; ++index)
            host_complex_data[index] =
                expected_spectrum[spectrum_offset + (size_t)index];
        host_complex_data[0].y = 0.0f;
        if ((length & 1) == 0)
            host_complex_data[spectrum_length - 1].y = 0.0f;
    }
    CUDA_TRY(cudaMemcpy(device_storage, storage, total * sizeof(*storage),
                        cudaMemcpyHostToDevice));
    CUFFT_TRY(cufftExecC2R(inverse_plan, complex_data, real_data));
    CUDA_TRY(cudaStreamSynchronize(stream));
    CUDA_TRY(cudaMemcpy(storage, device_storage, total * sizeof(*storage),
                        cudaMemcpyDeviceToHost));
    for (int batch_index = 0; batch_index < batch; ++batch_index) {
        const size_t actual_offset =
            kGuard + (size_t)batch_index * 2u * (size_t)spectrum_length;
        const size_t expected_offset = (size_t)batch_index * (size_t)length;
        if (!check_real_values(storage + actual_offset,
                               expected_inverse + expected_offset,
                               (size_t)length,
                               "in-place C2R unnormalized inverse"))
            goto cleanup;
    }
    if (!check_real_guards(storage, total, "in-place C2R"))
        goto cleanup;

    printf("PASS in-place padded R2C/C2R n=%d batch=%d odd=%s guards\n",
           length, batch, (length & 1) ? "yes" : "no");
    passed = 1;

cleanup:
    if (inverse_plan) (void)cufftDestroy(inverse_plan);
    if (forward_plan) (void)cufftDestroy(forward_plan);
    if (device_storage) (void)cudaFree(device_storage);
    free(expected_inverse);
    free(expected_spectrum);
    free(storage);
    return passed;
}

static int test_errors(void)
{
    cufftHandle plan = 0;
    cufftResult result = cufftPlan1d(&plan, 0, CUFFT_C2C, 1);
    if (result != CUFFT_INVALID_SIZE) {
        fprintf(stderr, "zero-length plan returned %d, expected INVALID_SIZE\n",
                (int)result);
        if (plan) (void)cufftDestroy(plan);
        return 0;
    }
    result = cufftPlan1d(&plan, 16, CUFFT_C2C, 0);
    if (result != CUFFT_INVALID_SIZE) {
        fprintf(stderr, "zero batch returned %d, expected INVALID_SIZE\n",
                (int)result);
        if (plan) (void)cufftDestroy(plan);
        return 0;
    }
    result = cufftPlan1d(&plan, 513, CUFFT_C2C, 1);
    if (result != CUFFT_INVALID_SIZE) {
        fprintf(stderr, "unsupported n=513 returned %d, expected INVALID_SIZE\n",
                (int)result);
        if (plan) (void)cufftDestroy(plan);
        return 0;
    }
    result = cufftPlan1d(NULL, 8, CUFFT_C2C, 1);
    if (result != CUFFT_INVALID_VALUE) {
        fprintf(stderr, "null plan output returned %d, expected INVALID_VALUE\n",
                (int)result);
        return 0;
    }
    result = cufftPlan1d(&plan, 8, (cufftType)0x7fff, 1);
    if (result != CUFFT_INVALID_TYPE) {
        fprintf(stderr, "invalid transform type returned %d, expected INVALID_TYPE\n",
                (int)result);
        if (plan) (void)cufftDestroy(plan);
        return 0;
    }
    result = cufftExecC2C(0, NULL, NULL, CUFFT_FORWARD);
    if (result != CUFFT_INVALID_PLAN) {
        fprintf(stderr, "invalid plan execution returned %d\n", (int)result);
        return 0;
    }
    result = cufftPlan1d(&plan, 8, CUFFT_C2C, 1);
    if (result != CUFFT_SUCCESS) {
        fprintf(stderr, "plan for stale-handle test failed: %d\n", (int)result);
        return 0;
    }
    result = cufftDestroy(plan);
    if (result != CUFFT_SUCCESS) {
        fprintf(stderr, "destroy for stale-handle test failed: %d\n",
                (int)result);
        return 0;
    }
    result = cufftExecC2C(plan, NULL, NULL, CUFFT_FORWARD);
    if (result != CUFFT_INVALID_PLAN) {
        fprintf(stderr,
                "stale plan execution returned %d, expected INVALID_PLAN\n",
                (int)result);
        return 0;
    }
    printf("PASS cuFFT invalid size, output pointer, type and plan statuses\n");
    return 1;
}

static int test_context_lifetime(void)
{
    CUcontext first = NULL, second = NULL;
    unsigned long long first_id = 0, second_id = 0, current_id = 0;
    cufftHandle stale = 0, fresh = 0;

    if (cuInit(0) != CUDA_SUCCESS ||
        cuCtxCreate_v2(&first, 0, 0) != CUDA_SUCCESS ||
        cuCtxGetId(first, &first_id) != CUDA_SUCCESS ||
        cufftPlan1d(&stale, 16, CUFFT_C2C, 1) != CUFFT_SUCCESS ||
        cuCtxDestroy_v2(first) != CUDA_SUCCESS ||
        cuCtxCreate_v2(&second, 0, 0) != CUDA_SUCCESS ||
        cuCtxGetId(NULL, &second_id) != CUDA_SUCCESS ||
        cuCtxGetId(second, &current_id) != CUDA_SUCCESS ||
        second_id == first_id || second_id != current_id ||
        cuCtxGetId(first, &current_id) == CUDA_SUCCESS ||
        cufftPlan1d(&fresh, 16, CUFFT_C2C, 1) != CUFFT_SUCCESS ||
        cufftSetStream(stale, NULL) != CUFFT_INVALID_PLAN ||
        cufftDestroy(fresh) != CUFFT_SUCCESS ||
        cuCtxDestroy_v2(second) != CUDA_SUCCESS) {
        fprintf(stderr, "cuFFT plan or CUDA context identity failed across context recreation\n");
        return 0;
    }
    puts("PASS CUDA context IDs and cuFFT plans across context recreation");
    return 1;
}

static int run_context_c2c_roundtrip(cufftHandle plan,
                                    cufftComplex *device_input,
                                    cufftComplex *device_output,
                                    const char *name)
{
    enum { length = 8 };
    cufftComplex input[length] = {{0.0f, 0.0f}};
    cufftComplex spectrum[length];
    cufftComplex result[length];
    input[0].x = 1.0f;

    if (!check_cuda(cudaMemcpy(device_input, input, sizeof(input),
                               cudaMemcpyHostToDevice), name) ||
        !check_cufft(cufftExecC2C(plan, device_input, device_output,
                                  CUFFT_FORWARD), name) ||
        !check_cuda(cudaDeviceSynchronize(), name) ||
        !check_cuda(cudaMemcpy(spectrum, device_output, sizeof(spectrum),
                               cudaMemcpyDeviceToHost), name))
        return 0;
    for (int index = 0; index < length; ++index) {
        if (!close_float(spectrum[index].x, 1.0f) ||
            !close_float(spectrum[index].y, 0.0f)) {
            fprintf(stderr, "%s forward result mismatch at %d\n", name, index);
            return 0;
        }
    }

    if (!check_cufft(cufftExecC2C(plan, device_output, device_input,
                                  CUFFT_INVERSE), name) ||
        !check_cuda(cudaDeviceSynchronize(), name) ||
        !check_cuda(cudaMemcpy(result, device_input, sizeof(result),
                               cudaMemcpyDeviceToHost), name))
        return 0;
    for (int index = 0; index < length; ++index) {
        const float expected = index == 0 ? (float)length : 0.0f;
        if (!close_float(result[index].x, expected) ||
            !close_float(result[index].y, 0.0f)) {
            fprintf(stderr, "%s inverse result mismatch at %d\n", name, index);
            return 0;
        }
    }
    return 1;
}

static int test_interleaved_context_plans(void)
{
    int passed = 0;
    CUdevice device = 0;
    CUcontext primary = NULL;
    CUcontext explicit_context = NULL;
    CUcontext retained_primary = NULL;
    cufftHandle primary_plan = 0;
    cufftHandle explicit_plan = 0;
    cufftComplex *primary_input = NULL, *primary_output = NULL;
    cufftComplex *explicit_input = NULL, *explicit_output = NULL;
    int primary_retained = 0;

    if (!check_cuda(cuDeviceGet(&device, 0), "cuDeviceGet") ||
        !check_cuda(cuCtxGetCurrent(&primary), "cuCtxGetCurrent(primary)") ||
        !primary ||
        !check_cuda(cuDevicePrimaryCtxRetain(&retained_primary, device),
                    "cuDevicePrimaryCtxRetain") ||
        retained_primary != primary) {
        fprintf(stderr, "could not retain the current primary context\n");
        goto cleanup;
    }
    primary_retained = 1;
    if (!check_cufft(cufftPlan1d(&primary_plan, 8, CUFFT_C2C, 1),
                     "primary cufftPlan1d") ||
        !check_cuda(cudaMalloc((void **)&primary_input,
                               8u * sizeof(*primary_input)),
                    "primary cudaMalloc(input)") ||
        !check_cuda(cudaMalloc((void **)&primary_output,
                               8u * sizeof(*primary_output)),
                    "primary cudaMalloc(output)"))
        goto cleanup;

    if (!check_cuda(cuCtxCreate(&explicit_context, 0, device),
                    "cuCtxCreate(explicit)") ||
        !check_cufft(cufftPlan1d(&explicit_plan, 8, CUFFT_C2C, 1),
                     "explicit cufftPlan1d") ||
        !check_cuda(cudaMalloc((void **)&explicit_input,
                               8u * sizeof(*explicit_input)),
                    "explicit cudaMalloc(input)") ||
        !check_cuda(cudaMalloc((void **)&explicit_output,
                               8u * sizeof(*explicit_output)),
                    "explicit cudaMalloc(output)"))
        goto cleanup;

    if (!run_context_c2c_roundtrip(explicit_plan, explicit_input,
                                   explicit_output, "explicit context FFT"))
        goto cleanup;
    if (!check_cuda(cuCtxSetCurrent(primary), "cuCtxSetCurrent(primary)"))
        goto cleanup;
    if (cufftExecC2C(explicit_plan, explicit_input, explicit_output,
                     CUFFT_FORWARD) != CUFFT_INVALID_PLAN) {
        fprintf(stderr, "explicit plan was accepted in the primary context\n");
        goto cleanup;
    }
    if (!run_context_c2c_roundtrip(primary_plan, primary_input,
                                   primary_output, "primary context FFT"))
        goto cleanup;

    if (!check_cuda(cuCtxSetCurrent(explicit_context),
                    "cuCtxSetCurrent(explicit)"))
        goto cleanup;
    if (cufftExecC2C(primary_plan, primary_input, primary_output,
                     CUFFT_FORWARD) != CUFFT_INVALID_PLAN) {
        fprintf(stderr, "primary plan was accepted in the explicit context\n");
        goto cleanup;
    }
    if (!run_context_c2c_roundtrip(explicit_plan, explicit_input,
                                   explicit_output, "explicit context FFT"))
        goto cleanup;

    if (!check_cuda(cuCtxSetCurrent(primary), "cuCtxSetCurrent(primary)") ||
        !run_context_c2c_roundtrip(primary_plan, primary_input,
                                   primary_output, "primary context FFT"))
        goto cleanup;

    if (!check_cuda(cuCtxSetCurrent(explicit_context),
                    "cuCtxSetCurrent(explicit cleanup)") ||
        !check_cufft(cufftDestroy(explicit_plan),
                     "cufftDestroy(explicit)") ||
        !check_cuda(cudaFree(explicit_output), "cudaFree(explicit output)"))
        goto cleanup;
    explicit_plan = 0;
    explicit_output = NULL;
    if (!check_cuda(cudaFree(explicit_input), "cudaFree(explicit input)"))
        goto cleanup;
    explicit_input = NULL;
    if (!check_cuda(cuCtxDestroy(explicit_context), "cuCtxDestroy(explicit)"))
        goto cleanup;
    explicit_context = NULL;
    if (!check_cuda(cuCtxSetCurrent(primary), "cuCtxSetCurrent(primary after destroy)"))
        goto cleanup;

    /* The destroyed plan becomes stale; pruning it must leave the retained
     * primary plan and its device allocations untouched. */
    if (cufftExecC2C(explicit_plan, NULL, NULL, CUFFT_FORWARD) !=
            CUFFT_INVALID_PLAN ||
        cufftDestroy(explicit_plan) != CUFFT_INVALID_PLAN ||
        !run_context_c2c_roundtrip(primary_plan, primary_input,
                                   primary_output, "primary after explicit destroy")) {
        fprintf(stderr, "destroyed explicit plan invalidated the primary plan\n");
        goto cleanup;
    }

    puts("PASS interleaved cuFFT plans in retained primary and explicit contexts");
    passed = 1;

cleanup:
    if (explicit_context) {
        (void)cuCtxSetCurrent(explicit_context);
        if (explicit_plan)
            (void)cufftDestroy(explicit_plan);
        if (explicit_output)
            (void)cudaFree(explicit_output);
        if (explicit_input)
            (void)cudaFree(explicit_input);
        (void)cuCtxDestroy(explicit_context);
    }
    if (primary) {
        (void)cuCtxSetCurrent(primary);
        if (primary_plan)
            (void)cufftDestroy(primary_plan);
        if (primary_output)
            (void)cudaFree(primary_output);
        if (primary_input)
            (void)cudaFree(primary_input);
    }
    if (primary_retained)
        (void)cuDevicePrimaryCtxRelease_v2(device);
    return passed;
}

int main(void)
{
    cudaStream_t stream = NULL;
    int passed = 0;
    if (!test_context_lifetime() || !test_errors())
        goto cleanup;
    if (!check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                    "cudaStreamCreateWithFlags"))
        goto cleanup;
    if (!test_c2c(1, 2, stream) || !test_c2c(16, 2, stream) ||
        !test_c2c(7, 3, stream) || !test_c2c(511, 1, stream) ||
        !test_c2c_in_place(16, 2, stream) ||
        !test_c2c_large_impulse(stream) ||
        !test_r2c_c2r_out_of_place(16, 2, stream) ||
        !test_r2c_c2r_out_of_place(15, 2, stream) ||
        !test_r2c_c2r_in_place(16, 2, stream) ||
        !test_r2c_c2r_in_place(15, 2, stream))
        goto cleanup;
    if (!test_interleaved_context_plans())
        goto cleanup;
    passed = 1;
    printf("PASS cuFFT single precision 1D suite\n");

cleanup:
    if (stream)
        (void)cudaStreamDestroy(stream);
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
