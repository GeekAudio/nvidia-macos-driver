#include <cufft.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const float kSentinel = -913.25f;

static int
check_cuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess)
        return 1;
    fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(status));
    return 0;
}

static int
check_cufft(cufftResult status, const char *operation)
{
    if (status == CUFFT_SUCCESS)
        return 1;
    fprintf(stderr, "%s failed: cuFFT status %d\n", operation, status);
    return 0;
}

static cufftComplex
sample_complex(int batch, int index)
{
    return (cufftComplex){(float)((batch + 2 * index) % 7 - 3),
                          (float)((2 * batch + index * 3) % 9 - 4)};
}

static cufftReal
sample_real(int batch, int index)
{
    return (float)((batch + 3 * index) % 11 - 5);
}

static cufftComplex
sample_spectrum(int batch, int index)
{
    return (cufftComplex){(float)((batch + 2 * index) % 7 - 3),
                          (float)((2 * batch + index * 3) % 9 - 4)};
}

static int
run_strided_complex(cudaStream_t stream)
{
    enum { length = 5, batches = 3, in_stride = 2, in_distance = 16,
           out_stride = 2, out_distance = 18, in_span = 41, out_span = 45,
           guard = 4 };
    int n[] = {length};
    int inembed[] = {length};
    int onembed[] = {length};
    const size_t input_count = guard + in_span + guard;
    const size_t output_count = guard + out_span + guard;
    cufftComplex *host_input = malloc(input_count * sizeof(*host_input));
    cufftComplex *host_output = malloc(output_count * sizeof(*host_output));
    cufftComplex *device_input = NULL, *device_output = NULL;
    cufftHandle plan = 0;
    int passed = 0;
    if (!host_input || !host_output)
        goto cleanup;
    for (size_t index = 0; index < input_count; ++index)
        host_input[index] = (cufftComplex){kSentinel, kSentinel};
    for (size_t index = 0; index < output_count; ++index)
        host_output[index] = (cufftComplex){kSentinel, kSentinel};
    for (int batch = 0; batch < batches; ++batch)
        for (int index = 0; index < length; ++index)
            host_input[guard + (size_t)batch * in_distance +
                       (size_t)index * in_stride] = sample_complex(batch, index);

    if (!check_cuda(cudaMalloc((void **)&device_input,
                               input_count * sizeof(*device_input)),
                    "cudaMalloc strided complex input") ||
        !check_cuda(cudaMalloc((void **)&device_output,
                               output_count * sizeof(*device_output)),
                    "cudaMalloc strided complex output") ||
        !check_cuda(cudaMemcpy(device_input, host_input,
                               input_count * sizeof(*device_input),
                               cudaMemcpyHostToDevice),
                    "initialize strided complex input") ||
        !check_cuda(cudaMemcpy(device_output, host_output,
                               output_count * sizeof(*device_output),
                               cudaMemcpyHostToDevice),
                    "initialize strided complex output") ||
        !check_cufft(cufftCreate(&plan), "cufftCreate"))
        goto cleanup;
    if (!check_cufft(cufftSetStream(plan, stream), "cufftSetStream before make"))
        goto cleanup;
    size_t unsupported_work_size = SIZE_MAX;
    if (cufftMakePlanMany(plan, 3, n, NULL, 1, 1, NULL, 1, 1,
                          CUFFT_C2C, batches, &unsupported_work_size) !=
            CUFFT_NOT_SUPPORTED || unsupported_work_size != 0) {
        fputs("rank-3 MakePlanMany was not rejected explicitly\n",
              stderr);
        goto cleanup;
    }
    size_t work_size = SIZE_MAX;
    if (!check_cufft(cufftMakePlanMany(plan, 1, n, inembed,
                                       in_stride, in_distance, onembed,
                                       out_stride, out_distance, CUFFT_C2C,
                                       batches, &work_size),
                     "cufftMakePlanMany strided complex") || work_size != 0) {
        fprintf(stderr, "expected zero cuFFT workspace, received %zu\n", work_size);
        goto cleanup;
    }
    if (cufftMakePlanMany(plan, 1, n, inembed, in_stride, in_distance,
                          onembed, out_stride, out_distance, CUFFT_C2C,
                          batches, &unsupported_work_size) != CUFFT_INVALID_PLAN) {
        fputs("a configured MakePlanMany handle was accepted a second time\n",
              stderr);
        goto cleanup;
    }
    if (cufftExecC2C(plan, device_input + guard, device_output + guard,
                     CUFFT_FORWARD) != CUFFT_SUCCESS ||
        !check_cuda(cudaStreamSynchronize(stream), "synchronize strided C2C") ||
        !check_cuda(cudaMemcpy(host_output, device_output,
                               output_count * sizeof(*device_output),
                               cudaMemcpyDeviceToHost),
                    "read strided complex output"))
        goto cleanup;

    for (int batch = 0; batch < batches; ++batch) {
        for (int output_index = 0; output_index < length; ++output_index) {
            double expected_real = 0.0, expected_imaginary = 0.0;
            for (int input_index = 0; input_index < length; ++input_index) {
                const cufftComplex value = sample_complex(batch, input_index);
                const double angle = -6.2831853071795864769 *
                    (double)output_index * (double)input_index / (double)length;
                expected_real += (double)value.x * cos(angle) -
                                 (double)value.y * sin(angle);
                expected_imaginary += (double)value.x * sin(angle) +
                                      (double)value.y * cos(angle);
            }
            const cufftComplex actual = host_output[
                guard + (size_t)batch * out_distance +
                (size_t)output_index * out_stride];
            if (fabs((double)actual.x - expected_real) > 1.0e-4 ||
                fabs((double)actual.y - expected_imaginary) > 1.0e-4) {
                fprintf(stderr, "strided C2C [%d,%d] differs from CPU DFT\n",
                        batch, output_index);
                goto cleanup;
            }
        }
    }
    for (size_t index = 0; index < output_count; ++index) {
        const size_t offset = index < guard ? 0 : index - guard;
        const bool logical = index >= guard && offset < out_span &&
            offset % out_distance < (size_t)length * out_stride &&
            offset % out_stride == 0;
        if (!logical &&
            (host_output[index].x != kSentinel ||
             host_output[index].y != kSentinel)) {
            fprintf(stderr, "strided C2C modified output gap %zu\n", index);
            goto cleanup;
        }
    }
    cufftHandle invalid_rank_plan = -1;
    if (cufftPlanMany(&invalid_rank_plan, 0, n, NULL, 1, 1, NULL, 1, 1,
                      CUFFT_C2C, 1) != CUFFT_INVALID_VALUE ||
        invalid_rank_plan != 0) {
        fputs("rank-zero PlanMany was not rejected as invalid\n", stderr);
        goto cleanup;
    }
    puts("PASS cuFFT PlanMany strided batched C2C and MakePlanMany workspace query");
    passed = 1;

cleanup:
    if (plan)
        (void)cufftDestroy(plan);
    if (device_input)
        (void)cudaFree(device_input);
    if (device_output)
        (void)cudaFree(device_output);
    free(host_input);
    free(host_output);
    return passed;
}

static int
run_strided_real(void)
{
    enum { length = 5, half = length / 2 + 1, batches = 3,
           input_stride = 2, input_distance = 14, input_span = 37,
           output_stride = 2, output_distance = 10, output_span = 25,
           guard = 4 };
    int n[] = {length};
    int inembed[] = {length};
    int outembed[] = {half};
    const size_t input_count = guard + input_span + guard;
    const size_t output_count = guard + output_span + guard;
    cufftReal *host_input = malloc(input_count * sizeof(*host_input));
    cufftComplex *host_output = malloc(output_count * sizeof(*host_output));
    cufftReal *device_input = NULL;
    cufftComplex *device_output = NULL;
    cufftComplex *host_spectrum = NULL;
    cufftReal *host_real = NULL;
    cufftComplex *device_spectrum = NULL;
    cufftReal *device_real = NULL;
    cufftHandle plan = 0;
    int passed = 0;
    if (!host_input || !host_output)
        goto cleanup;
    for (size_t index = 0; index < input_count; ++index)
        host_input[index] = kSentinel;
    for (size_t index = 0; index < output_count; ++index)
        host_output[index] = (cufftComplex){kSentinel, kSentinel};
    for (int batch = 0; batch < batches; ++batch)
        for (int index = 0; index < length; ++index)
            host_input[guard + (size_t)batch * input_distance +
                       (size_t)index * input_stride] = sample_real(batch, index);

    if (!check_cuda(cudaMalloc((void **)&device_input,
                               input_count * sizeof(*device_input)),
                    "cudaMalloc strided R2C input") ||
        !check_cuda(cudaMalloc((void **)&device_output,
                               output_count * sizeof(*device_output)),
                    "cudaMalloc strided R2C output") ||
        !check_cuda(cudaMemcpy(device_input, host_input,
                               input_count * sizeof(*device_input),
                               cudaMemcpyHostToDevice),
                    "initialize strided R2C input") ||
        !check_cuda(cudaMemcpy(device_output, host_output,
                               output_count * sizeof(*device_output),
                               cudaMemcpyHostToDevice),
                    "initialize strided R2C output") ||
        !check_cufft(cufftPlanMany(&plan, 1, n, inembed, input_stride,
                                   input_distance, outembed, output_stride,
                                   output_distance, CUFFT_R2C, batches),
                     "cufftPlanMany strided R2C"))
        goto cleanup;
    if (cufftExecR2C(plan, device_input + guard, device_output + guard) !=
            CUFFT_SUCCESS ||
        !check_cuda(cudaDeviceSynchronize(), "synchronize strided R2C") ||
        !check_cuda(cudaMemcpy(host_output, device_output,
                               output_count * sizeof(*device_output),
                               cudaMemcpyDeviceToHost),
                    "read strided R2C output"))
        goto cleanup;

    for (int batch = 0; batch < batches; ++batch) {
        for (int frequency = 0; frequency < half; ++frequency) {
            double expected_real = 0.0, expected_imaginary = 0.0;
            for (int index = 0; index < length; ++index) {
                const double angle = -6.2831853071795864769 *
                    (double)frequency * (double)index / (double)length;
                expected_real += (double)sample_real(batch, index) * cos(angle);
                expected_imaginary += (double)sample_real(batch, index) * sin(angle);
            }
            const cufftComplex actual = host_output[
                guard + (size_t)batch * output_distance +
                (size_t)frequency * output_stride];
            if (fabs((double)actual.x - expected_real) > 1.0e-4 ||
                fabs((double)actual.y - expected_imaginary) > 1.0e-4) {
                fprintf(stderr, "strided R2C [%d,%d] differs from CPU DFT\n",
                        batch, frequency);
                goto cleanup;
            }
        }
    }
    for (size_t index = 0; index < output_count; ++index) {
        const size_t offset = index >= guard ? index - guard : SIZE_MAX;
        const bool logical = offset < output_span &&
            offset / output_distance < batches &&
            offset % output_distance < (size_t)half * output_stride &&
            offset % output_stride == 0;
        if (!logical &&
            (host_output[index].x != kSentinel ||
             host_output[index].y != kSentinel)) {
            fprintf(stderr, "strided R2C modified output gap %zu\n", index);
            goto cleanup;
        }
    }
    (void)cufftDestroy(plan);
    plan = 0;
    (void)cudaFree(device_input);
    device_input = NULL;
    (void)cudaFree(device_output);
    device_output = NULL;
    free(host_input);
    host_input = NULL;
    free(host_output);
    host_output = NULL;

    /* Exercise the inverse layout independently with a strided half spectrum. */
    host_spectrum = malloc(output_count * sizeof(*host_spectrum));
    host_real = malloc(input_count * sizeof(*host_real));
    if (!host_spectrum || !host_real) {
        goto cleanup;
    }
    for (size_t index = 0; index < output_count; ++index)
        host_spectrum[index] = (cufftComplex){kSentinel, kSentinel};
    for (size_t index = 0; index < input_count; ++index)
        host_real[index] = kSentinel;
    for (int batch = 0; batch < batches; ++batch)
        for (int index = 0; index < half; ++index)
            host_spectrum[guard + (size_t)batch * output_distance +
                          (size_t)index * output_stride] =
                sample_spectrum(batch, index);
    if (!check_cuda(cudaMalloc((void **)&device_spectrum,
                               output_count * sizeof(*device_spectrum)),
                    "cudaMalloc strided C2R input") ||
        !check_cuda(cudaMalloc((void **)&device_real,
                               input_count * sizeof(*device_real)),
                    "cudaMalloc strided C2R output") ||
        !check_cuda(cudaMemcpy(device_spectrum, host_spectrum,
                               output_count * sizeof(*device_spectrum),
                               cudaMemcpyHostToDevice),
                    "initialize strided C2R input") ||
        !check_cuda(cudaMemcpy(device_real, host_real,
                               input_count * sizeof(*device_real),
                               cudaMemcpyHostToDevice),
                    "initialize strided C2R output") ||
        !check_cufft(cufftPlanMany(&plan, 1, n, outembed, output_stride,
                                   output_distance, inembed, input_stride,
                                   input_distance, CUFFT_C2R, batches),
                     "cufftPlanMany strided C2R")) {
        goto cleanup;
    }
    if (cufftExecC2R(plan, device_spectrum + guard, device_real + guard) !=
            CUFFT_SUCCESS ||
        !check_cuda(cudaDeviceSynchronize(), "synchronize strided C2R") ||
        !check_cuda(cudaMemcpy(host_real, device_real,
                               input_count * sizeof(*device_real),
                               cudaMemcpyDeviceToHost),
                    "read strided C2R output")) {
        goto cleanup;
    }
    for (int batch = 0; batch < batches; ++batch) {
        for (int output_index = 0; output_index < length; ++output_index) {
            double expected = 0.0;
            for (int frequency = 0; frequency < length; ++frequency) {
                const cufftComplex value = frequency < half
                    ? sample_spectrum(batch, frequency)
                    : (cufftComplex){sample_spectrum(batch, length - frequency).x,
                                     -sample_spectrum(batch, length - frequency).y};
                const double angle = 6.2831853071795864769 *
                    (double)frequency * (double)output_index / (double)length;
                expected += (double)value.x * cos(angle) -
                            (double)value.y * sin(angle);
            }
            const cufftReal actual = host_real[
                guard + (size_t)batch * input_distance +
                (size_t)output_index * input_stride];
            if (fabs((double)actual - expected) > 1.0e-4) {
                fprintf(stderr, "strided C2R [%d,%d] differs from CPU DFT\n",
                        batch, output_index);
                goto cleanup;
            }
        }
    }
    for (size_t index = 0; index < input_count; ++index) {
        const size_t offset = index >= guard ? index - guard : SIZE_MAX;
        const bool logical = offset < input_span &&
            offset / input_distance < batches &&
            offset % input_distance < (size_t)length * input_stride &&
            offset % input_stride == 0;
        if (!logical && host_real[index] != kSentinel) {
            fprintf(stderr, "strided C2R modified output gap %zu\n", index);
            goto cleanup;
        }
    }
    puts("PASS cuFFT PlanMany strided batched R2C and C2R");
    passed = 1;
    (void)cufftDestroy(plan);
    plan = 0;
    (void)cudaFree(device_spectrum);
    (void)cudaFree(device_real);
    device_spectrum = NULL;
    device_real = NULL;
    free(host_spectrum);
    host_spectrum = NULL;
    free(host_real);
    host_real = NULL;

cleanup:
    if (plan)
        (void)cufftDestroy(plan);
    if (device_input)
        (void)cudaFree(device_input);
    if (device_output)
        (void)cudaFree(device_output);
    if (device_spectrum)
        (void)cudaFree(device_spectrum);
    if (device_real)
        (void)cudaFree(device_real);
    free(host_input);
    free(host_output);
    free(host_spectrum);
    free(host_real);
    return passed;
}

static void
reference_dft_2d(const cufftComplex *input,
                 cufftComplex *output,
                 int nx,
                 int ny,
                 int batches,
                 int direction)
{
    const double sign = direction == CUFFT_FORWARD ? -1.0 : 1.0;
    const double tau = 6.283185307179586476925286766559;
    const size_t matrix_size = (size_t)nx * (size_t)ny;
    for (int batch = 0; batch < batches; ++batch) {
        const size_t base = (size_t)batch * matrix_size;
        for (int kx = 0; kx < nx; ++kx) {
            for (int ky = 0; ky < ny; ++ky) {
                double real = 0.0;
                double imaginary = 0.0;
                for (int x = 0; x < nx; ++x) {
                    for (int y = 0; y < ny; ++y) {
                        const cufftComplex value =
                            input[base + (size_t)x * (size_t)ny + (size_t)y];
                        const double angle = sign * tau *
                            ((double)kx * (double)x / (double)nx +
                             (double)ky * (double)y / (double)ny);
                        real += (double)value.x * cos(angle) -
                                (double)value.y * sin(angle);
                        imaginary += (double)value.x * sin(angle) +
                                     (double)value.y * cos(angle);
                    }
                }
                output[base + (size_t)kx * (size_t)ny + (size_t)ky] =
                    (cufftComplex){(float)real, (float)imaginary};
            }
        }
    }
}

static int
run_rank2_c2c(int nx, int ny, int batches, int creator, cudaStream_t stream)
{
    enum { guard = 4 };
    const size_t matrix_size = (size_t)nx * (size_t)ny;
    const size_t count = matrix_size * (size_t)batches;
    const size_t total = count + 2u * guard;
    cufftComplex *host_input = malloc(total * sizeof(*host_input));
    cufftComplex *host_output = malloc(total * sizeof(*host_output));
    cufftComplex *expected = malloc(count * sizeof(*expected));
    cufftComplex *original = malloc(count * sizeof(*original));
    cufftComplex *device_input = NULL;
    cufftComplex *device_output = NULL;
    cufftHandle plan = 0;
    int passed = 0;
    if (!host_input || !host_output || !expected || !original)
        goto cleanup;
    for (size_t index = 0; index < total; ++index) {
        host_input[index] = (cufftComplex){kSentinel, kSentinel};
        host_output[index] = (cufftComplex){kSentinel, kSentinel};
    }
    for (int batch = 0; batch < batches; ++batch)
        for (size_t index = 0; index < matrix_size; ++index)
            host_input[guard + (size_t)batch * matrix_size + index] =
                sample_complex(batch, (int)index);
    memcpy(original, host_input + guard, count * sizeof(*original));
    reference_dft_2d(host_input + guard, expected, nx, ny, batches,
                     CUFFT_FORWARD);

    if (!check_cuda(cudaMalloc((void **)&device_input,
                               total * sizeof(*device_input)),
                    "cudaMalloc rank-2 C2C input"))
        goto cleanup;
    if (creator == 2) {
        device_output = device_input;
    } else if (!check_cuda(cudaMalloc((void **)&device_output,
                                      total * sizeof(*device_output)),
                           "cudaMalloc rank-2 C2C output")) {
        goto cleanup;
    }
    if (!check_cuda(cudaMemcpy(device_input, host_input,
                               total * sizeof(*device_input),
                               cudaMemcpyHostToDevice),
                    "initialize rank-2 C2C input") ||
        (!((creator == 2)) &&
         !check_cuda(cudaMemcpy(device_output, host_output,
                                total * sizeof(*device_output),
                                cudaMemcpyHostToDevice),
                     "initialize rank-2 C2C output")))
        goto cleanup;

    int dimensions[] = {nx, ny};
    if (creator == 0) {
        int inembed[] = {nx, ny};
        int onembed[] = {nx, ny};
        cufftHandle unsupported = -1;
        if (cufftPlanMany(&unsupported, 2, dimensions, inembed, 2,
                          nx * ny, onembed, 1, nx * ny, CUFFT_C2C,
                          batches) != CUFFT_NOT_SUPPORTED || unsupported != 0) {
            fputs("rank-2 non-contiguous PlanMany layout was accepted\n",
                  stderr);
            goto cleanup;
        }
        if (!check_cufft(cufftPlanMany(&plan, 2, dimensions, inembed, 1,
                                       nx * ny, onembed, 1, nx * ny,
                                       CUFFT_C2C, batches),
                         "cufftPlanMany rank-2 C2C"))
            goto cleanup;
    } else if (creator == 1) {
        size_t work_size = SIZE_MAX;
        if (!check_cufft(cufftCreate(&plan), "cufftCreate rank-2 C2C") ||
            !check_cufft(cufftSetStream(plan, stream),
                         "cufftSetStream before rank-2 make") ||
            !check_cufft(cufftMakePlanMany(plan, 2, dimensions, NULL, 1, 0,
                                           NULL, 1, 0, CUFFT_C2C, batches,
                                           &work_size),
                         "cufftMakePlanMany rank-2 C2C") || work_size != 0) {
            fputs("rank-2 C2C MakePlanMany did not use zero workspace\n",
                  stderr);
            goto cleanup;
        }
    } else {
        if (!check_cufft(cufftPlan2d(&plan, nx, ny, CUFFT_C2C),
                         "cufftPlan2d C2C"))
            goto cleanup;
    }
    if (!check_cufft(cufftSetStream(plan, stream), "cufftSetStream rank-2") ||
        cufftExecC2C(plan, device_input + guard, device_output + guard,
                     CUFFT_FORWARD) != CUFFT_SUCCESS ||
        !check_cuda(cudaStreamSynchronize(stream), "synchronize rank-2 C2C") ||
        !check_cuda(cudaMemcpy(host_output, device_output,
                               total * sizeof(*device_output),
                               cudaMemcpyDeviceToHost),
                    "read rank-2 C2C output"))
        goto cleanup;
    for (size_t index = 0; index < count; ++index) {
        const cufftComplex actual = host_output[guard + index];
        const cufftComplex reference = expected[index];
        const float real_tolerance = 5.0e-4f + 5.0e-4f * fabsf(reference.x);
        const float imag_tolerance = 5.0e-4f + 5.0e-4f * fabsf(reference.y);
        if (!isfinite(actual.x) || !isfinite(actual.y) ||
            fabsf(actual.x - reference.x) > real_tolerance ||
            fabsf(actual.y - reference.y) > imag_tolerance) {
            fprintf(stderr,
                    "rank-2 C2C creator=%d [%zu] differs from CPU DFT\n",
                    creator, index);
            goto cleanup;
        }
    }
    for (size_t index = 0; index < guard; ++index) {
        const size_t tail = total - guard + index;
        if (host_output[index].x != kSentinel ||
            host_output[index].y != kSentinel ||
            host_output[tail].x != kSentinel ||
            host_output[tail].y != kSentinel) {
            fputs("rank-2 C2C changed an output guard\n", stderr);
            goto cleanup;
        }
    }

    /* A second pass verifies CUFFT_INVERSE is unnormalized and tests both
     * out-of-place and in-place execution. */
    if (cufftExecC2C(plan, device_output + guard, device_input + guard,
                     CUFFT_INVERSE) != CUFFT_SUCCESS ||
        !check_cuda(cudaStreamSynchronize(stream),
                    "synchronize rank-2 C2C inverse") ||
        !check_cuda(cudaMemcpy(host_input, device_input,
                               total * sizeof(*device_input),
                               cudaMemcpyDeviceToHost),
                    "read rank-2 C2C inverse"))
        goto cleanup;
    for (size_t index = 0; index < count; ++index) {
        const cufftComplex actual = host_input[guard + index];
        const float expected_real = original[index].x * (float)matrix_size;
        const float expected_imaginary = original[index].y * (float)matrix_size;
        if (fabsf(actual.x - expected_real) >
                8.0e-4f + 8.0e-4f * fabsf(expected_real) ||
            fabsf(actual.y - expected_imaginary) >
                8.0e-4f + 8.0e-4f * fabsf(expected_imaginary)) {
            fprintf(stderr, "rank-2 C2C inverse [%zu] was not unnormalized\n",
                    index);
            goto cleanup;
        }
    }
    for (size_t index = 0; index < guard; ++index) {
        const size_t tail = total - guard + index;
        if (host_input[index].x != kSentinel ||
            host_input[index].y != kSentinel ||
            host_input[tail].x != kSentinel ||
            host_input[tail].y != kSentinel) {
            fputs("rank-2 C2C changed an input guard\n", stderr);
            goto cleanup;
        }
    }
    printf("PASS rank-2 C2C %dx%d batch=%d creator=%d%s\n", nx, ny,
           batches, creator, creator == 2 ? " in-place" : "");
    passed = 1;

cleanup:
    if (plan)
        (void)cufftDestroy(plan);
    if (device_input)
        (void)cudaFree(device_input);
    if (device_output && device_output != device_input)
        (void)cudaFree(device_output);
    free(host_input);
    free(host_output);
    free(expected);
    free(original);
    return passed;
}

static void
reference_dft_2d_z(const cufftDoubleComplex *input,
                   cufftDoubleComplex *output,
                   int nx,
                   int ny,
                   int batches,
                   int direction)
{
    const double sign = direction == CUFFT_FORWARD ? -1.0 : 1.0;
    const double tau = 6.283185307179586476925286766559;
    const size_t matrix_size = (size_t)nx * (size_t)ny;
    for (int batch = 0; batch < batches; ++batch) {
        const size_t base = (size_t)batch * matrix_size;
        for (int kx = 0; kx < nx; ++kx) {
            for (int ky = 0; ky < ny; ++ky) {
                double real = 0.0;
                double imaginary = 0.0;
                for (int x = 0; x < nx; ++x) {
                    for (int y = 0; y < ny; ++y) {
                        const cufftDoubleComplex value =
                            input[base + (size_t)x * (size_t)ny + (size_t)y];
                        const double angle = sign * tau *
                            ((double)kx * (double)x / (double)nx +
                             (double)ky * (double)y / (double)ny);
                        real += value.x * cos(angle) - value.y * sin(angle);
                        imaginary += value.x * sin(angle) +
                                     value.y * cos(angle);
                    }
                }
                output[base + (size_t)kx * (size_t)ny + (size_t)ky] =
                    (cufftDoubleComplex){real, imaginary};
            }
        }
    }
}

static int
run_rank2_z2z(int nx, int ny, int batches, cudaStream_t stream)
{
    enum { guard = 4 };
    const size_t matrix_size = (size_t)nx * (size_t)ny;
    const size_t count = matrix_size * (size_t)batches;
    const size_t total = count + 2u * guard;
    const cufftDoubleComplex sentinel = {kSentinel, -kSentinel};
    cufftDoubleComplex *host_input = malloc(total * sizeof(*host_input));
    cufftDoubleComplex *host_output = malloc(total * sizeof(*host_output));
    cufftDoubleComplex *expected = malloc(count * sizeof(*expected));
    cufftDoubleComplex *original = malloc(count * sizeof(*original));
    cufftDoubleComplex *device_input = NULL;
    cufftDoubleComplex *device_output = NULL;
    cufftHandle plan = 0;
    int passed = 0;
    if (!host_input || !host_output || !expected || !original)
        goto cleanup;
    for (size_t index = 0; index < total; ++index) {
        host_input[index] = sentinel;
        host_output[index] = sentinel;
    }
    for (int batch = 0; batch < batches; ++batch)
        for (size_t index = 0; index < matrix_size; ++index)
            host_input[guard + (size_t)batch * matrix_size + index] =
                (cufftDoubleComplex){
                    (double)((int)((index * 5u + (size_t)batch * 3u) % 13u) - 6)
                        * 0.125,
                    (double)((int)((index * 7u + (size_t)batch * 2u) % 11u) - 5)
                        * 0.0625};
    memcpy(original, host_input + guard, count * sizeof(*original));
    reference_dft_2d_z(host_input + guard, expected, nx, ny, batches,
                       CUFFT_FORWARD);

    if (!check_cuda(cudaMalloc((void **)&device_input,
                               total * sizeof(*device_input)),
                    "cudaMalloc rank-2 Z2Z input") ||
        !check_cuda(cudaMalloc((void **)&device_output,
                               total * sizeof(*device_output)),
                    "cudaMalloc rank-2 Z2Z output") ||
        !check_cuda(cudaMemcpy(device_input, host_input,
                               total * sizeof(*device_input),
                               cudaMemcpyHostToDevice),
                    "initialize rank-2 Z2Z input") ||
        !check_cuda(cudaMemcpy(device_output, host_output,
                               total * sizeof(*device_output),
                               cudaMemcpyHostToDevice),
                    "initialize rank-2 Z2Z output"))
        goto cleanup;

    int dimensions[] = {nx, ny};
    if (!check_cufft(cufftPlanMany(&plan, 2, dimensions, NULL, 1, 0, NULL, 1,
                                   0, CUFFT_Z2Z, batches),
                     "cufftPlanMany rank-2 Z2Z") ||
        !check_cufft(cufftSetStream(plan, stream),
                     "cufftSetStream rank-2 Z2Z") ||
        cufftExecZ2Z(plan, device_input + guard, device_output + guard,
                     CUFFT_FORWARD) != CUFFT_SUCCESS ||
        !check_cuda(cudaStreamSynchronize(stream), "synchronize rank-2 Z2Z") ||
        !check_cuda(cudaMemcpy(host_output, device_output,
                               total * sizeof(*device_output),
                               cudaMemcpyDeviceToHost),
                    "read rank-2 Z2Z output"))
        goto cleanup;
    for (size_t index = 0; index < count; ++index) {
        const cufftDoubleComplex actual = host_output[guard + index];
        const cufftDoubleComplex reference = expected[index];
        const double real_tolerance = 2.0e-9 + 2.0e-9 * fabs(reference.x);
        const double imag_tolerance = 2.0e-9 + 2.0e-9 * fabs(reference.y);
        if (!isfinite(actual.x) || !isfinite(actual.y) ||
            fabs(actual.x - reference.x) > real_tolerance ||
            fabs(actual.y - reference.y) > imag_tolerance) {
            fprintf(stderr, "rank-2 Z2Z [%zu] differs from CPU DFT\n", index);
            goto cleanup;
        }
    }
    for (size_t index = 0; index < guard; ++index) {
        const size_t tail = total - guard + index;
        if (host_output[index].x != sentinel.x ||
            host_output[index].y != sentinel.y ||
            host_output[tail].x != sentinel.x ||
            host_output[tail].y != sentinel.y) {
            fputs("rank-2 Z2Z changed an output guard\n", stderr);
            goto cleanup;
        }
    }
    if (cufftExecZ2Z(plan, device_output + guard, device_input + guard,
                     CUFFT_INVERSE) != CUFFT_SUCCESS ||
        !check_cuda(cudaStreamSynchronize(stream),
                    "synchronize rank-2 Z2Z inverse") ||
        !check_cuda(cudaMemcpy(host_input, device_input,
                               total * sizeof(*device_input),
                               cudaMemcpyDeviceToHost),
                    "read rank-2 Z2Z inverse"))
        goto cleanup;
    for (size_t index = 0; index < count; ++index) {
        const cufftDoubleComplex actual = host_input[guard + index];
        if (fabs(actual.x - original[index].x * (double)matrix_size) >
                2.0e-9 + 2.0e-9 * fabs(original[index].x * (double)matrix_size) ||
            fabs(actual.y - original[index].y * (double)matrix_size) >
                2.0e-9 + 2.0e-9 * fabs(original[index].y * (double)matrix_size)) {
            fprintf(stderr, "rank-2 Z2Z inverse [%zu] was not unnormalized\n",
                    index);
            goto cleanup;
        }
    }
    for (size_t index = 0; index < guard; ++index) {
        const size_t tail = total - guard + index;
        if (host_input[index].x != sentinel.x ||
            host_input[index].y != sentinel.y ||
            host_input[tail].x != sentinel.x ||
            host_input[tail].y != sentinel.y) {
            fputs("rank-2 Z2Z changed an input guard\n", stderr);
            goto cleanup;
        }
    }
    puts("PASS rank-2 Z2Z PlanMany and CPU reference");
    passed = 1;

cleanup:
    if (plan)
        (void)cufftDestroy(plan);
    if (device_input)
        (void)cudaFree(device_input);
    if (device_output)
        (void)cudaFree(device_output);
    free(host_input);
    free(host_output);
    free(expected);
    free(original);
    return passed;
}

int
main(void)
{
    cudaStream_t stream = NULL;
    int passed = 0;
    if (!check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                    "create PlanMany stream"))
        goto cleanup;
    passed = run_strided_complex(stream);
    if (passed)
        passed = run_strided_real();
    if (passed)
        passed = run_rank2_c2c(3, 4, 2, 0, stream);
    if (passed)
        passed = run_rank2_c2c(2, 5, 2, 1, stream);
    if (passed)
        passed = run_rank2_c2c(4, 3, 1, 2, stream);
    if (passed)
        passed = run_rank2_z2z(3, 4, 2, stream);

cleanup:
    if (stream)
        (void)cudaStreamDestroy(stream);
    return passed ? 0 : 1;
}
