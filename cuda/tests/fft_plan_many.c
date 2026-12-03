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
    if (cufftMakePlanMany(plan, 2, n, NULL, 1, 1, NULL, 1, 1,
                          CUFFT_C2C, batches, &unsupported_work_size) !=
            CUFFT_NOT_SUPPORTED || unsupported_work_size != 0) {
        fputs("multidimensional MakePlanMany was not rejected explicitly\n",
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
    cufftHandle unsupported_plan = -1;
    if (cufftPlanMany(&unsupported_plan, 2, n, NULL, 1, 1, NULL, 1, 1,
                      CUFFT_C2C, 1) != CUFFT_NOT_SUPPORTED) {
        fputs("multidimensional PlanMany was not rejected\n", stderr);
        goto cleanup;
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

cleanup:
    if (stream)
        (void)cudaStreamDestroy(stream);
    return passed ? 0 : 1;
}
