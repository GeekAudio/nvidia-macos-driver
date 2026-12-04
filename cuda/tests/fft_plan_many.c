#include <cufft.h>
#include <cufftXt.h>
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
    int rank4_dimensions[] = {2, 2, 2, 2};
    if (cufftMakePlanMany(plan, 4, rank4_dimensions, NULL, 1, 1, NULL, 1, 1,
                          CUFFT_C2C, batches, &unsupported_work_size) !=
            CUFFT_NOT_SUPPORTED || unsupported_work_size != 0) {
        fputs("rank-4 MakePlanMany was not rejected explicitly\n",
              stderr);
        goto cleanup;
    }
    size_t work_size = SIZE_MAX;
    if (!check_cufft(cufftMakePlanMany(plan, 1, n, inembed,
                                       in_stride, in_distance, onembed,
                                       out_stride, out_distance, CUFFT_C2C,
                                       batches, &work_size),
                     "cufftMakePlanMany strided complex") ||
        work_size != 2u * (size_t)length * (size_t)batches *
                         sizeof(cufftComplex)) {
        fprintf(stderr, "unexpected strided C2C workspace, received %zu\n",
                work_size);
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
    const bool use_xt = creator == 3;
    const size_t matrix_size = (size_t)nx * (size_t)ny;
    const size_t count = matrix_size * (size_t)batches;
    const size_t total = count + 2u * guard;
    cufftComplex *host_input = malloc(total * sizeof(*host_input));
    cufftComplex *host_output = malloc(total * sizeof(*host_output));
    cufftComplex *expected = malloc(count * sizeof(*expected));
    cufftComplex *original = malloc(count * sizeof(*original));
    cufftComplex *device_input = NULL;
    cufftComplex *device_output = NULL;
    void *work_area = NULL;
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
        cufftHandle overlapping = -1;
        const cufftResult overlap_status = cufftPlanMany(
            &overlapping, 2, dimensions, inembed, 1, nx * ny,
            onembed, 2, 2, CUFFT_C2C, batches);
        if (overlap_status != CUFFT_NOT_SUPPORTED || overlapping != 0) {
            if (overlap_status == CUFFT_SUCCESS)
                (void)cufftDestroy(overlapping);
            fputs("rank-2 PlanMany did not reject overlapping output batches\n",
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
                         "cufftMakePlanMany rank-2 C2C") ||
            work_size != 3u * (size_t)nx * (size_t)ny * (size_t)batches *
                             sizeof(cufftComplex)) {
            fputs("rank-2 C2C MakePlanMany returned an unexpected workspace\n",
                  stderr);
            goto cleanup;
        }
    } else if (use_xt) {
        long long int shape[] = {nx, ny};
        long long int embed[] = {nx, ny};
        size_t bytes = 0;
        if (!check_cufft(cufftCreate(&plan), "cufftCreate rank-2 C2C Xt") ||
            !check_cufft(cufftSetAutoAllocation(plan, 0), "disable auto workspace") ||
            !check_cufft(cufftXtMakePlanMany(plan, 2, shape, embed, 1, nx * ny,
                                             CUDA_C_32F, embed, 1, nx * ny,
                                             CUDA_C_32F, batches, &bytes, CUDA_C_32F),
                         "cufftXtMakePlanMany rank-2 C2C") ||
            !check_cuda(cudaMalloc(&work_area, bytes), "rank-2 Xt work area") ||
            !check_cufft(cufftSetWorkArea(plan, work_area), "bind rank-2 Xt work area"))
            goto cleanup;
    } else {
        if (!check_cufft(cufftPlan2d(&plan, nx, ny, CUFFT_C2C),
                         "cufftPlan2d C2C"))
            goto cleanup;
    }
    if (!check_cufft(cufftSetStream(plan, stream), "cufftSetStream rank-2"))
        goto cleanup;
    cufftResult execution = use_xt
        ? cufftXtExec(plan, device_input + guard, device_output + guard, CUFFT_FORWARD)
        : cufftExecC2C(plan, device_input + guard, device_output + guard, CUFFT_FORWARD);
    if (execution != CUFFT_SUCCESS ||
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
    execution = use_xt
        ? cufftXtExec(plan, device_output + guard, device_input + guard, CUFFT_INVERSE)
        : cufftExecC2C(plan, device_output + guard, device_input + guard, CUFFT_INVERSE);
    if (execution != CUFFT_SUCCESS ||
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
           batches, creator, use_xt ? " Xt caller workspace" :
                         (creator == 2 ? " in-place" : ""));
    passed = 1;

cleanup:
    if (plan)
        (void)cufftDestroy(plan);
    if (work_area)
        (void)cudaFree(work_area);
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

static int
create_rank2_real_plan(cufftHandle *plan,
                       int nx,
                       int ny,
                       int batches,
                       cufftType type,
                       int creator,
                       cudaStream_t stream)
{
    if (creator == 2)
        return batches == 1 &&
               check_cufft(cufftPlan2d(plan, nx, ny, type),
                           "cufftPlan2d real");

    int dimensions[] = {nx, ny};
    const int half = ny / 2 + 1;
    const bool forward = type == CUFFT_R2C || type == CUFFT_D2Z;
    int inembed[] = {nx, forward ? ny : half};
    int onembed[] = {nx, forward ? half : ny};
    const int idist = nx * inembed[1];
    const int odist = nx * onembed[1];
    if (creator == 0) {
        if (!check_cufft(cufftPlanMany(plan, 2, dimensions, inembed, 1, idist,
                                       onembed, 1, odist, type, batches),
                         "cufftPlanMany rank-2 real"))
            return 0;
    } else {
        size_t work_size = SIZE_MAX;
        const size_t complex_element_bytes =
            (type == CUFFT_D2Z || type == CUFFT_Z2D)
                ? sizeof(cufftDoubleComplex)
                : sizeof(cufftComplex);
        const size_t real_element_bytes =
            (type == CUFFT_D2Z || type == CUFFT_Z2D)
                ? sizeof(cufftDoubleReal)
                : sizeof(cufftReal);
        const size_t element_count =
            (size_t)nx * (size_t)ny * (size_t)batches;
        const size_t expected_work_size =
            3u * element_count * complex_element_bytes +
            element_count * real_element_bytes;
        if (!check_cufft(cufftCreate(plan), "cufftCreate rank-2 real") ||
            !check_cufft(cufftSetStream(*plan, stream),
                         "cufftSetStream before real make") ||
            !check_cufft(cufftMakePlanMany(*plan, 2, dimensions, inembed, 1,
                                           idist, onembed, 1, odist, type,
                                           batches, &work_size),
                         "cufftMakePlanMany rank-2 real") ||
            work_size != expected_work_size) {
            fputs("rank-2 real MakePlanMany returned unexpected workspace\n",
                  stderr);
            return 0;
        }
    }
    return check_cufft(cufftSetStream(*plan, stream),
                       "cufftSetStream rank-2 real");
}

static void
reference_r2c_2d(const cufftReal *input,
                 cufftComplex *output,
                 int nx,
                 int ny,
                 int batches)
{
    const double tau = 6.283185307179586476925286766559;
    const int half = ny / 2 + 1;
    for (int batch = 0; batch < batches; ++batch) {
        for (int kx = 0; kx < nx; ++kx) {
            for (int ky = 0; ky < half; ++ky) {
                double real = 0.0;
                double imaginary = 0.0;
                for (int x = 0; x < nx; ++x) {
                    for (int y = 0; y < ny; ++y) {
                        const double angle = -tau *
                            ((double)kx * (double)x / (double)nx +
                             (double)ky * (double)y / (double)ny);
                        const cufftReal value = input[
                            (size_t)batch * (size_t)nx * (size_t)ny +
                            (size_t)x * (size_t)ny + (size_t)y];
                        real += (double)value * cos(angle);
                        imaginary += (double)value * sin(angle);
                    }
                }
                output[((size_t)batch * (size_t)nx + (size_t)kx) *
                           (size_t)half + (size_t)ky] =
                    (cufftComplex){(float)real, (float)imaginary};
            }
        }
    }
}

static void
reference_c2r_2d(const cufftComplex *input,
                 cufftReal *output,
                 int nx,
                 int ny,
                 int batches)
{
    const double tau = 6.283185307179586476925286766559;
    const int half = ny / 2 + 1;
    for (int batch = 0; batch < batches; ++batch) {
        for (int x = 0; x < nx; ++x) {
            for (int y = 0; y < ny; ++y) {
                double real = 0.0;
                for (int kx = 0; kx < nx; ++kx) {
                    for (int ky = 0; ky < ny; ++ky) {
                        const int source_kx = ky < half ? kx : (nx - kx) % nx;
                        const int source_ky = ky < half ? ky : ny - ky;
                        cufftComplex value = input[
                            ((size_t)batch * (size_t)nx +
                             (size_t)source_kx) * (size_t)half +
                            (size_t)source_ky];
                        if (ky >= half)
                            value.y = -value.y;
                        const double angle = tau *
                            ((double)kx * (double)x / (double)nx +
                             (double)ky * (double)y / (double)ny);
                        real += (double)value.x * cos(angle) -
                                (double)value.y * sin(angle);
                    }
                }
                output[((size_t)batch * (size_t)nx + (size_t)x) *
                           (size_t)ny + (size_t)y] = (float)real;
            }
        }
    }
}

static int
run_rank2_real_float(int nx,
                     int ny,
                     int batches,
                     int creator,
                     cudaStream_t stream)
{
    enum { guard = 4 };
    const size_t real_count = (size_t)nx * (size_t)ny * (size_t)batches;
    const size_t packed_count = (size_t)nx * (size_t)(ny / 2 + 1) *
                                (size_t)batches;
    const size_t real_total = real_count + 2u * guard;
    const size_t packed_total = packed_count + 2u * guard;
    cufftReal *host_input = malloc(real_total * sizeof(*host_input));
    cufftReal *host_inverse = malloc(real_total * sizeof(*host_inverse));
    cufftComplex *host_packed = malloc(packed_total * sizeof(*host_packed));
    cufftComplex *expected_packed = malloc(packed_count *
                                           sizeof(*expected_packed));
    cufftReal *expected_inverse = malloc(real_count *
                                         sizeof(*expected_inverse));
    cufftReal *device_input = NULL;
    cufftReal *device_inverse = NULL;
    cufftComplex *device_packed = NULL;
    cufftHandle forward_plan = 0;
    cufftHandle inverse_plan = 0;
    int passed = 0;
    if (!host_input || !host_inverse || !host_packed || !expected_packed ||
        !expected_inverse)
        goto cleanup;
    for (size_t index = 0; index < real_total; ++index) {
        host_input[index] = kSentinel;
        host_inverse[index] = kSentinel;
    }
    for (size_t index = 0; index < packed_total; ++index)
        host_packed[index] = (cufftComplex){kSentinel, kSentinel};
    for (int batch = 0; batch < batches; ++batch)
        for (int index = 0; index < nx * ny; ++index)
            host_input[guard + (size_t)batch * (size_t)nx * (size_t)ny +
                       (size_t)index] = sample_real(batch, index);
    reference_r2c_2d(host_input + guard, expected_packed, nx, ny, batches);
    reference_c2r_2d(expected_packed, expected_inverse, nx, ny, batches);

    if (!check_cuda(cudaMalloc((void **)&device_input,
                               real_total * sizeof(*device_input)),
                    "cudaMalloc rank-2 R2C input") ||
        !check_cuda(cudaMalloc((void **)&device_packed,
                               packed_total * sizeof(*device_packed)),
                    "cudaMalloc rank-2 R2C packed output") ||
        !check_cuda(cudaMalloc((void **)&device_inverse,
                               real_total * sizeof(*device_inverse)),
                    "cudaMalloc rank-2 C2R output") ||
        !check_cuda(cudaMemcpy(device_input, host_input,
                               real_total * sizeof(*device_input),
                               cudaMemcpyHostToDevice),
                    "initialize rank-2 R2C input") ||
        !check_cuda(cudaMemcpy(device_packed, host_packed,
                               packed_total * sizeof(*device_packed),
                               cudaMemcpyHostToDevice),
                    "initialize rank-2 packed output") ||
        !check_cuda(cudaMemcpy(device_inverse, host_inverse,
                               real_total * sizeof(*device_inverse),
                               cudaMemcpyHostToDevice),
                    "initialize rank-2 C2R output"))
        goto cleanup;
    if (!create_rank2_real_plan(&forward_plan, nx, ny, batches, CUFFT_R2C,
                                creator, stream))
        goto cleanup;
    if (creator != 2 &&
        cufftExecR2C(forward_plan, device_input + guard,
                     (cufftComplex *)(device_input + guard)) !=
            CUFFT_NOT_SUPPORTED) {
        fputs("explicit rank-2 real embeds accepted in-place storage\n",
              stderr);
        goto cleanup;
    }
    if (
        cufftExecR2C(forward_plan, device_input + guard,
                     device_packed + guard) != CUFFT_SUCCESS ||
        !check_cuda(cudaStreamSynchronize(stream),
                    "synchronize rank-2 R2C") ||
        !check_cuda(cudaMemcpy(host_packed, device_packed,
                               packed_total * sizeof(*device_packed),
                               cudaMemcpyDeviceToHost),
                    "read rank-2 R2C output"))
        goto cleanup;
    for (size_t index = 0; index < packed_count; ++index) {
        const cufftComplex actual = host_packed[guard + index];
        const cufftComplex expected = expected_packed[index];
        if (!isfinite(actual.x) || !isfinite(actual.y) ||
            fabsf(actual.x - expected.x) >
                8.0e-4f + 8.0e-4f * fabsf(expected.x) ||
            fabsf(actual.y - expected.y) >
                8.0e-4f + 8.0e-4f * fabsf(expected.y)) {
            fprintf(stderr, "rank-2 R2C %dx%d [%zu] differs from CPU DFT\n",
                    nx, ny, index);
            goto cleanup;
        }
    }
    for (size_t index = 0; index < guard; ++index) {
        const size_t real_tail = real_total - guard + index;
        const size_t packed_tail = packed_total - guard + index;
        if (host_input[index] != kSentinel ||
            host_input[real_tail] != kSentinel ||
            host_packed[index].x != kSentinel ||
            host_packed[index].y != kSentinel ||
            host_packed[packed_tail].x != kSentinel ||
            host_packed[packed_tail].y != kSentinel) {
            fputs("rank-2 R2C changed an input/output guard\n", stderr);
            goto cleanup;
        }
    }
    if (!create_rank2_real_plan(&inverse_plan, nx, ny, batches, CUFFT_C2R,
                                creator == 0 ? 1 : creator, stream))
        goto cleanup;
    if (creator != 2 &&
        cufftExecC2R(inverse_plan, device_packed + guard,
                     (cufftReal *)(device_packed + guard)) !=
            CUFFT_NOT_SUPPORTED) {
        fputs("explicit rank-2 inverse embeds accepted in-place storage\n",
              stderr);
        goto cleanup;
    }
    if (
        cufftExecC2R(inverse_plan, device_packed + guard,
                     device_inverse + guard) != CUFFT_SUCCESS ||
        !check_cuda(cudaStreamSynchronize(stream),
                    "synchronize rank-2 C2R") ||
        !check_cuda(cudaMemcpy(host_inverse, device_inverse,
                               real_total * sizeof(*device_inverse),
                               cudaMemcpyDeviceToHost),
                    "read rank-2 C2R output"))
        goto cleanup;
    for (size_t index = 0; index < real_count; ++index) {
        const cufftReal actual = host_inverse[guard + index];
        const cufftReal expected = expected_inverse[index];
        if (!isfinite(actual) || fabsf(actual - expected) >
                1.5e-3f + 1.0e-3f * fabsf(expected)) {
            fprintf(stderr, "rank-2 C2R %dx%d [%zu] differs from CPU DFT\n",
                    nx, ny, index);
            goto cleanup;
        }
    }
    for (size_t index = 0; index < guard; ++index) {
        const size_t tail = real_total - guard + index;
        if (host_inverse[index] != kSentinel ||
            host_inverse[tail] != kSentinel) {
            fputs("rank-2 C2R changed an output guard\n", stderr);
            goto cleanup;
        }
    }
    printf("PASS rank-2 R2C/C2R %dx%d batch=%d creator=%d\n",
           nx, ny, batches, creator);
    passed = 1;

cleanup:
    if (forward_plan)
        (void)cufftDestroy(forward_plan);
    if (inverse_plan)
        (void)cufftDestroy(inverse_plan);
    if (device_input)
        (void)cudaFree(device_input);
    if (device_packed)
        (void)cudaFree(device_packed);
    if (device_inverse)
        (void)cudaFree(device_inverse);
    free(host_input);
    free(host_inverse);
    free(host_packed);
    free(expected_packed);
    free(expected_inverse);
    return passed;
}

static int
run_rank2_real_in_place_float(int nx, int ny, cudaStream_t stream)
{
    enum { guard = 4, batches = 1 };
    const int half = ny / 2 + 1;
    const size_t row_pitch = 2u * (size_t)half;
    const size_t padded_count = (size_t)nx * row_pitch;
    const size_t total = padded_count + 2u * guard;
    const size_t real_count = (size_t)nx * (size_t)ny;
    cufftReal *storage = malloc(total * sizeof(*storage));
    cufftReal *dense_input = malloc(real_count * sizeof(*dense_input));
    cufftComplex *expected_packed = malloc((size_t)nx * (size_t)half *
                                            sizeof(*expected_packed));
    cufftReal *expected_inverse = malloc(real_count *
                                         sizeof(*expected_inverse));
    cufftReal *device_storage = NULL;
    cufftHandle plan = 0;
    int passed = 0;
    if (!storage || !dense_input || !expected_packed || !expected_inverse)
        goto cleanup;
    for (size_t index = 0; index < total; ++index)
        storage[index] = kSentinel;
    for (int row = 0; row < nx; ++row) {
        for (int column = 0; column < ny; ++column) {
            const cufftReal value = sample_real(0, row * ny + column);
            dense_input[(size_t)row * (size_t)ny + (size_t)column] = value;
            storage[guard + (size_t)row * row_pitch + (size_t)column] = value;
        }
    }
    reference_r2c_2d(dense_input, expected_packed, nx, ny, batches);
    reference_c2r_2d(expected_packed, expected_inverse, nx, ny, batches);
    if (!check_cuda(cudaMalloc((void **)&device_storage,
                               total * sizeof(*device_storage)),
                    "cudaMalloc in-place rank-2 real") ||
        !check_cuda(cudaMemcpy(device_storage, storage,
                               total * sizeof(*device_storage),
                               cudaMemcpyHostToDevice),
                    "initialize in-place rank-2 real") ||
        !create_rank2_real_plan(&plan, nx, ny, batches, CUFFT_R2C, 2, stream) ||
        cufftExecR2C(plan, device_storage + guard,
                     (cufftComplex *)(device_storage + guard)) != CUFFT_SUCCESS ||
        !check_cuda(cudaStreamSynchronize(stream),
                    "synchronize in-place rank-2 R2C") ||
        !check_cuda(cudaMemcpy(storage, device_storage,
                               total * sizeof(*device_storage),
                               cudaMemcpyDeviceToHost),
                    "read in-place rank-2 R2C"))
        goto cleanup;
    for (int row = 0; row < nx; ++row) {
        for (int column = 0; column < half; ++column) {
            cufftComplex actual;
            const size_t offset = (size_t)guard * sizeof(*storage) +
                (size_t)row * row_pitch * sizeof(*storage) +
                (size_t)column * sizeof(actual);
            memcpy(&actual, (const unsigned char *)storage + offset,
                   sizeof(actual));
            const cufftComplex expected =
                expected_packed[(size_t)row * (size_t)half +
                                (size_t)column];
            if (fabsf(actual.x - expected.x) >
                    8.0e-4f + 8.0e-4f * fabsf(expected.x) ||
                fabsf(actual.y - expected.y) >
                    8.0e-4f + 8.0e-4f * fabsf(expected.y)) {
                fputs("in-place rank-2 R2C differs from CPU DFT\n", stderr);
                goto cleanup;
            }
        }
    }
    for (size_t index = 0; index < guard; ++index) {
        if (storage[index] != kSentinel ||
            storage[guard + padded_count + index] != kSentinel) {
            fputs("in-place rank-2 R2C changed a storage guard\n", stderr);
            goto cleanup;
        }
    }
    (void)cufftDestroy(plan);
    plan = 0;
    if (!create_rank2_real_plan(&plan, nx, ny, batches, CUFFT_C2R, 2, stream) ||
        cufftExecC2R(plan, (cufftComplex *)(device_storage + guard),
                     device_storage + guard) != CUFFT_SUCCESS ||
        !check_cuda(cudaStreamSynchronize(stream),
                    "synchronize in-place rank-2 C2R") ||
        !check_cuda(cudaMemcpy(storage, device_storage,
                               total * sizeof(*device_storage),
                               cudaMemcpyDeviceToHost),
                    "read in-place rank-2 C2R"))
        goto cleanup;
    for (int row = 0; row < nx; ++row) {
        for (int column = 0; column < ny; ++column) {
            const size_t index = (size_t)row * (size_t)ny +
                                 (size_t)column;
            const cufftReal actual = storage[
                guard + (size_t)row * row_pitch + (size_t)column];
            const cufftReal expected = expected_inverse[index];
            if (fabsf(actual - expected) >
                    1.5e-3f + 1.0e-3f * fabsf(expected)) {
                fputs("in-place rank-2 C2R differs from CPU DFT\n", stderr);
                goto cleanup;
            }
        }
    }
    for (size_t index = 0; index < guard; ++index) {
        if (storage[index] != kSentinel ||
            storage[guard + padded_count + index] != kSentinel) {
            fputs("in-place rank-2 C2R changed a storage guard\n", stderr);
            goto cleanup;
        }
    }
    puts("PASS in-place rank-2 R2C/C2R 3x5 with padded rows");
    passed = 1;

cleanup:
    if (plan)
        (void)cufftDestroy(plan);
    if (device_storage)
        (void)cudaFree(device_storage);
    free(storage);
    free(dense_input);
    free(expected_packed);
    free(expected_inverse);
    return passed;
}

static void
reference_d2z_2d(const cufftDoubleReal *input,
                 cufftDoubleComplex *output,
                 int nx,
                 int ny,
                 int batches)
{
    const double tau = 6.283185307179586476925286766559;
    const int half = ny / 2 + 1;
    for (int batch = 0; batch < batches; ++batch) {
        for (int kx = 0; kx < nx; ++kx) {
            for (int ky = 0; ky < half; ++ky) {
                double real = 0.0;
                double imaginary = 0.0;
                for (int x = 0; x < nx; ++x) {
                    for (int y = 0; y < ny; ++y) {
                        const double angle = -tau *
                            ((double)kx * (double)x / (double)nx +
                             (double)ky * (double)y / (double)ny);
                        const cufftDoubleReal value = input[
                            (size_t)batch * (size_t)nx * (size_t)ny +
                            (size_t)x * (size_t)ny + (size_t)y];
                        real += value * cos(angle);
                        imaginary += value * sin(angle);
                    }
                }
                output[((size_t)batch * (size_t)nx + (size_t)kx) *
                           (size_t)half + (size_t)ky] =
                    (cufftDoubleComplex){real, imaginary};
            }
        }
    }
}

static void
reference_z2d_2d(const cufftDoubleComplex *input,
                 cufftDoubleReal *output,
                 int nx,
                 int ny,
                 int batches)
{
    const double tau = 6.283185307179586476925286766559;
    const int half = ny / 2 + 1;
    for (int batch = 0; batch < batches; ++batch) {
        for (int x = 0; x < nx; ++x) {
            for (int y = 0; y < ny; ++y) {
                double real = 0.0;
                for (int kx = 0; kx < nx; ++kx) {
                    for (int ky = 0; ky < ny; ++ky) {
                        const int source_kx = ky < half ? kx : (nx - kx) % nx;
                        const int source_ky = ky < half ? ky : ny - ky;
                        cufftDoubleComplex value = input[
                            ((size_t)batch * (size_t)nx +
                             (size_t)source_kx) * (size_t)half +
                            (size_t)source_ky];
                        if (ky >= half)
                            value.y = -value.y;
                        const double angle = tau *
                            ((double)kx * (double)x / (double)nx +
                             (double)ky * (double)y / (double)ny);
                        real += value.x * cos(angle) - value.y * sin(angle);
                    }
                }
                output[((size_t)batch * (size_t)nx + (size_t)x) *
                           (size_t)ny + (size_t)y] = real;
            }
        }
    }
}

static int
run_rank2_real_double(int nx,
                      int ny,
                      int batches,
                      int creator,
                      cudaStream_t stream)
{
    enum { guard = 4 };
    const size_t real_count = (size_t)nx * (size_t)ny * (size_t)batches;
    const size_t packed_count = (size_t)nx * (size_t)(ny / 2 + 1) *
                                (size_t)batches;
    const size_t real_total = real_count + 2u * guard;
    const size_t packed_total = packed_count + 2u * guard;
    const double sentinel = (double)kSentinel;
    cufftDoubleReal *host_input = malloc(real_total * sizeof(*host_input));
    cufftDoubleReal *host_inverse = malloc(real_total * sizeof(*host_inverse));
    cufftDoubleComplex *host_packed = malloc(packed_total *
                                             sizeof(*host_packed));
    cufftDoubleComplex *expected_packed = malloc(packed_count *
                                                  sizeof(*expected_packed));
    cufftDoubleReal *expected_inverse = malloc(real_count *
                                                sizeof(*expected_inverse));
    cufftDoubleReal *device_input = NULL;
    cufftDoubleReal *device_inverse = NULL;
    cufftDoubleComplex *device_packed = NULL;
    cufftHandle forward_plan = 0;
    cufftHandle inverse_plan = 0;
    int passed = 0;
    if (!host_input || !host_inverse || !host_packed || !expected_packed ||
        !expected_inverse)
        goto cleanup;
    for (size_t index = 0; index < real_total; ++index) {
        host_input[index] = sentinel;
        host_inverse[index] = sentinel;
    }
    for (size_t index = 0; index < packed_total; ++index)
        host_packed[index] = (cufftDoubleComplex){sentinel, -sentinel};
    for (int batch = 0; batch < batches; ++batch)
        for (int index = 0; index < nx * ny; ++index)
            host_input[guard + (size_t)batch * (size_t)nx * (size_t)ny +
                       (size_t)index] =
                (cufftDoubleReal)((int)((index * 7 + batch * 5 + 1) % 17) - 8)
                * 0.125;
    reference_d2z_2d(host_input + guard, expected_packed, nx, ny, batches);
    reference_z2d_2d(expected_packed, expected_inverse, nx, ny, batches);

    if (!check_cuda(cudaMalloc((void **)&device_input,
                               real_total * sizeof(*device_input)),
                    "cudaMalloc rank-2 D2Z input") ||
        !check_cuda(cudaMalloc((void **)&device_packed,
                               packed_total * sizeof(*device_packed)),
                    "cudaMalloc rank-2 D2Z packed output") ||
        !check_cuda(cudaMalloc((void **)&device_inverse,
                               real_total * sizeof(*device_inverse)),
                    "cudaMalloc rank-2 Z2D output") ||
        !check_cuda(cudaMemcpy(device_input, host_input,
                               real_total * sizeof(*device_input),
                               cudaMemcpyHostToDevice),
                    "initialize rank-2 D2Z input") ||
        !check_cuda(cudaMemcpy(device_packed, host_packed,
                               packed_total * sizeof(*device_packed),
                               cudaMemcpyHostToDevice),
                    "initialize rank-2 double packed output") ||
        !check_cuda(cudaMemcpy(device_inverse, host_inverse,
                               real_total * sizeof(*device_inverse),
                               cudaMemcpyHostToDevice),
                    "initialize rank-2 Z2D output"))
        goto cleanup;
    if (!create_rank2_real_plan(&forward_plan, nx, ny, batches, CUFFT_D2Z,
                                creator, stream))
        goto cleanup;
    if (creator != 2 &&
        cufftExecD2Z(forward_plan, device_input + guard,
                     (cufftDoubleComplex *)(device_input + guard)) !=
            CUFFT_NOT_SUPPORTED) {
        fputs("explicit rank-2 double embeds accepted in-place storage\n",
              stderr);
        goto cleanup;
    }
    if (
        cufftExecD2Z(forward_plan, device_input + guard,
                     device_packed + guard) != CUFFT_SUCCESS ||
        !check_cuda(cudaStreamSynchronize(stream),
                    "synchronize rank-2 D2Z") ||
        !check_cuda(cudaMemcpy(host_packed, device_packed,
                               packed_total * sizeof(*device_packed),
                               cudaMemcpyDeviceToHost),
                    "read rank-2 D2Z output"))
        goto cleanup;
    for (size_t index = 0; index < packed_count; ++index) {
        const cufftDoubleComplex actual = host_packed[guard + index];
        const cufftDoubleComplex expected = expected_packed[index];
        if (!isfinite(actual.x) || !isfinite(actual.y) ||
            fabs(actual.x - expected.x) > 2.0e-9 + 2.0e-9 * fabs(expected.x) ||
            fabs(actual.y - expected.y) > 2.0e-9 + 2.0e-9 * fabs(expected.y)) {
            fprintf(stderr, "rank-2 D2Z %dx%d [%zu] differs from CPU DFT\n",
                    nx, ny, index);
            goto cleanup;
        }
    }
    for (size_t index = 0; index < guard; ++index) {
        const size_t real_tail = real_total - guard + index;
        const size_t packed_tail = packed_total - guard + index;
        if (host_input[index] != sentinel ||
            host_input[real_tail] != sentinel ||
            host_packed[index].x != sentinel ||
            host_packed[index].y != -sentinel ||
            host_packed[packed_tail].x != sentinel ||
            host_packed[packed_tail].y != -sentinel) {
            fputs("rank-2 D2Z changed an input/output guard\n", stderr);
            goto cleanup;
        }
    }
    if (!create_rank2_real_plan(&inverse_plan, nx, ny, batches, CUFFT_Z2D,
                                creator == 0 ? 1 : creator, stream))
        goto cleanup;
    if (creator != 2 &&
        cufftExecZ2D(inverse_plan, device_packed + guard,
                     (cufftDoubleReal *)(device_packed + guard)) !=
            CUFFT_NOT_SUPPORTED) {
        fputs("explicit rank-2 double inverse embeds accepted in-place storage\n",
              stderr);
        goto cleanup;
    }
    if (
        cufftExecZ2D(inverse_plan, device_packed + guard,
                     device_inverse + guard) != CUFFT_SUCCESS ||
        !check_cuda(cudaStreamSynchronize(stream),
                    "synchronize rank-2 Z2D") ||
        !check_cuda(cudaMemcpy(host_inverse, device_inverse,
                               real_total * sizeof(*device_inverse),
                               cudaMemcpyDeviceToHost),
                    "read rank-2 Z2D output"))
        goto cleanup;
    for (size_t index = 0; index < real_count; ++index) {
        const cufftDoubleReal actual = host_inverse[guard + index];
        const cufftDoubleReal expected = expected_inverse[index];
        if (!isfinite(actual) ||
            fabs(actual - expected) > 2.0e-9 + 2.0e-9 * fabs(expected)) {
            fprintf(stderr, "rank-2 Z2D %dx%d [%zu] differs from CPU DFT\n",
                    nx, ny, index);
            goto cleanup;
        }
    }
    for (size_t index = 0; index < guard; ++index) {
        const size_t tail = real_total - guard + index;
        if (host_inverse[index] != sentinel ||
            host_inverse[tail] != sentinel) {
            fputs("rank-2 Z2D changed an output guard\n", stderr);
            goto cleanup;
        }
    }
    printf("PASS rank-2 D2Z/Z2D %dx%d batch=%d creator=%d\n",
           nx, ny, batches, creator);
    passed = 1;

cleanup:
    if (forward_plan)
        (void)cufftDestroy(forward_plan);
    if (inverse_plan)
        (void)cufftDestroy(inverse_plan);
    if (device_input)
        (void)cudaFree(device_input);
    if (device_packed)
        (void)cudaFree(device_packed);
    if (device_inverse)
        (void)cudaFree(device_inverse);
    free(host_input);
    free(host_inverse);
    free(host_packed);
    free(expected_packed);
    free(expected_inverse);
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
        passed = run_rank2_c2c(3, 5, 2, 3, stream);
    if (passed)
        passed = run_rank2_z2z(3, 4, 2, stream);
    if (passed)
        passed = run_rank2_real_float(2, 5, 2, 0, stream);
    if (passed)
        passed = run_rank2_real_float(3, 4, 2, 1, stream);
    if (passed)
        passed = run_rank2_real_float(3, 5, 1, 2, stream);
    if (passed)
        passed = run_rank2_real_float(2, 4, 2, 0, stream);
    if (passed)
        passed = run_rank2_real_in_place_float(3, 5, stream);
    if (passed)
        passed = run_rank2_real_double(2, 5, 2, 1, stream);
    if (passed)
        passed = run_rank2_real_double(3, 4, 1, 2, stream);

cleanup:
    if (stream)
        (void)cudaStreamDestroy(stream);
    return passed ? 0 : 1;
}
