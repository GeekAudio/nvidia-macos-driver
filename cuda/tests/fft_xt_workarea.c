#include <cufft.h>
#include <cufftXt.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REQUIRE(condition, ...)                                                \
    do {                                                                       \
        if (!(condition)) {                                                    \
            fprintf(stderr, "FAIL: ");                                        \
            fprintf(stderr, __VA_ARGS__);                                     \
            fputc('\n', stderr);                                               \
            goto cleanup;                                                     \
        }                                                                      \
    } while (0)

#define CHECK_CUFFT(call)                                                      \
    do {                                                                       \
        const cufftResult status_ = (call);                                    \
        REQUIRE(status_ == CUFFT_SUCCESS, "%s returned cuFFT status %d",     \
                #call, (int)status_);                                          \
    } while (0)

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        const cudaError_t status_ = (call);                                    \
        REQUIRE(status_ == cudaSuccess, "%s returned CUDA status %d (%s)",   \
                #call, (int)status_, cudaGetErrorString(status_));             \
    } while (0)

static cufftResult make_manual_plan(cufftHandle *plan, long long int length,
                                    long long int batch,
                                    cudaDataType input_type,
                                    cudaDataType output_type,
                                    cudaDataType execution_type,
                                    size_t *work_size)
{
    cufftResult status = cufftCreate(plan);
    if (status != CUFFT_SUCCESS)
        return status;
    status = cufftSetAutoAllocation(*plan, 0);
    if (status != CUFFT_SUCCESS)
        return status;
    return cufftXtMakePlanMany(*plan, 1, &length, NULL, 1, 1, input_type,
                               NULL, 1, 1, output_type, batch, work_size,
                               execution_type);
}

static int run_unit_complex(void)
{
    cufftHandle plan = 0;
    cufftComplex host_input[2] = {{1.25f, -2.5f}, {-3.0f, 4.5f}};
    cufftComplex host_output[2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    cufftComplex *device_input = NULL;
    cufftComplex *device_output = NULL;
    size_t work_size = SIZE_MAX;
    int passed = 0;

    CHECK_CUFFT(make_manual_plan(&plan, 1, 2, CUDA_C_32F, CUDA_C_32F,
                                CUDA_C_32F, &work_size));
    REQUIRE(work_size == 0, "unit C2C plan should require no workspace, got %zu",
            work_size);
    CHECK_CUDA(cudaMalloc((void **)&device_input, sizeof(host_input)));
    CHECK_CUDA(cudaMalloc((void **)&device_output, sizeof(host_output)));
    CHECK_CUDA(cudaMemcpy(device_input, host_input, sizeof(host_input),
                          cudaMemcpyHostToDevice));
    CHECK_CUFFT(cufftSetWorkArea(plan, NULL));
    CHECK_CUFFT(cufftXtExec(plan, device_input, device_output, CUFFT_FORWARD));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(host_output, device_output, sizeof(host_output),
                          cudaMemcpyDeviceToHost));
    REQUIRE(memcmp(host_input, host_output, sizeof(host_input)) == 0,
            "unit C2C XtExec should copy every batch element unchanged");
    passed = 1;

cleanup:
    if (plan)
        (void)cufftDestroy(plan);
    if (device_output)
        (void)cudaFree(device_output);
    if (device_input)
        (void)cudaFree(device_input);
    return passed;
}

static int run_manual_c2c(void)
{
    enum { kLength = 8, kBatch = 2, kGuardBytes = 32 };
    cufftHandle plan = 0;
    cufftComplex host_input[kLength * kBatch];
    cufftComplex host_output[kLength * kBatch];
    cufftComplex *device_input = NULL;
    cufftComplex *device_output = NULL;
    unsigned char *device_workspace = NULL;
    cufftComplex host_reference[kLength * kBatch];
    unsigned char *host_workspace = NULL;
    size_t work_size = SIZE_MAX;
    const size_t expected_work_size =
        2u * (size_t)kLength * (size_t)kBatch * sizeof(cufftComplex);
    int passed = 0;

    CHECK_CUFFT(make_manual_plan(&plan, kLength, kBatch, CUDA_C_32F,
                                CUDA_C_32F, CUDA_C_32F, &work_size));
    REQUIRE(work_size == expected_work_size,
            "C2C workspace is %zu; expected %zu", work_size,
            expected_work_size);
    size_t queried_size = 0;
    CHECK_CUFFT(cufftGetSize(plan, &queried_size));
    REQUIRE(queried_size == work_size, "plan and size query agree");
    REQUIRE(cufftGetSize(plan, NULL) == CUFFT_INVALID_VALUE,
            "NULL size output is rejected");
    for (int batch = 0; batch < kBatch; ++batch) {
        for (int index = 0; index < kLength; ++index) {
            host_input[batch * kLength + index] =
                (cufftComplex){(float)(batch + index * 2 - 4),
                               (float)(batch * 3 - index)};
        }
    }
    memset(host_output, 0, sizeof(host_output));
    CHECK_CUDA(cudaMalloc((void **)&device_input,
                          expected_work_size));
    CHECK_CUDA(cudaMalloc((void **)&device_output, sizeof(host_output)));
    CHECK_CUDA(cudaMemcpy(device_input, host_input, sizeof(host_input),
                          cudaMemcpyHostToDevice));

    REQUIRE(cufftXtExec(plan, device_input, device_output, CUFFT_FORWARD) ==
                CUFFT_NO_WORKSPACE,
            "manual plan execution without workspace must return NO_WORKSPACE");
    REQUIRE(cufftSetWorkArea(plan, NULL) == CUFFT_INVALID_VALUE,
            "missing nonzero work area must be rejected");
    REQUIRE(cufftSetWorkArea(plan, host_input) == CUFFT_INVALID_VALUE,
            "host-memory work area must be rejected");

    CHECK_CUDA(cudaMalloc((void **)&device_workspace,
                          expected_work_size + kGuardBytes));
    CHECK_CUDA(cudaMemset(device_workspace, 0xa5,
                          expected_work_size + kGuardBytes));
    REQUIRE(cufftSetWorkArea(plan,
                            device_workspace + kGuardBytes + 8u) ==
                CUFFT_INVALID_VALUE,
            "undersized but aligned device work area must be rejected");
    REQUIRE(cufftSetWorkArea(plan, device_workspace + 1) ==
                CUFFT_INVALID_VALUE,
            "misaligned work area must be rejected");
    CHECK_CUFFT(cufftSetWorkArea(plan, device_workspace));

    /* The API must reject a workspace that aliases input/output at execution. */
    CHECK_CUFFT(cufftSetWorkArea(plan, device_input));
    REQUIRE(cufftXtExec(plan, device_input, device_output, CUFFT_FORWARD) ==
                CUFFT_INVALID_VALUE,
            "work area overlapping input must fail before enqueue");
    CHECK_CUFFT(cufftSetWorkArea(plan, device_workspace));

    CHECK_CUFFT(cufftXtExec(plan, device_input, device_output, CUFFT_FORWARD));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(host_output, device_output, sizeof(host_output),
                          cudaMemcpyDeviceToHost));
    host_workspace = malloc(expected_work_size + kGuardBytes);
    REQUIRE(host_workspace != NULL, "host workspace inspection allocation failed");
    CHECK_CUDA(cudaMemcpy(host_workspace, device_workspace,
                          expected_work_size + kGuardBytes,
                          cudaMemcpyDeviceToHost));
    int workspace_changed = 0;
    for (size_t index = 0; index < expected_work_size; ++index)
        workspace_changed |= host_workspace[index] != 0xa5;
    REQUIRE(workspace_changed,
            "XtExec did not write into the caller-provided work area");
    for (size_t index = expected_work_size;
         index < expected_work_size + kGuardBytes; ++index)
        REQUIRE(host_workspace[index] == 0xa5,
                "XtExec modified work-area guard byte %zu", index);

    for (int batch = 0; batch < kBatch; ++batch) {
        for (int k = 0; k < kLength; ++k) {
            double real = 0.0;
            double imaginary = 0.0;
            for (int j = 0; j < kLength; ++j) {
                const double angle = -6.2831853071795864769 *
                    (double)j * (double)k / (double)kLength;
                const cufftComplex value = host_input[batch * kLength + j];
                real += value.x * cos(angle) - value.y * sin(angle);
                imaginary += value.x * sin(angle) + value.y * cos(angle);
            }
            host_reference[batch * kLength + k] =
                (cufftComplex){(float)real, (float)imaginary};
            const cufftComplex actual = host_output[batch * kLength + k];
            REQUIRE(fabsf(actual.x - host_reference[batch * kLength + k].x) <
                            1.0e-4f &&
                        fabsf(actual.y - host_reference[batch * kLength + k].y) <
                            1.0e-4f,
                    "C2C batch %d bin %d differs from CPU DFT", batch, k);
        }
    }
    passed = 1;

cleanup:
    free(host_workspace);
    if (device_workspace)
        (void)cudaFree(device_workspace);
    if (device_output)
        (void)cudaFree(device_output);
    if (device_input)
        (void)cudaFree(device_input);
    if (plan)
        (void)cufftDestroy(plan);
    return passed;
}

static int run_manual_real(void)
{
    enum { kLength = 8, kBatch = 2, kSpectrumLength = kLength / 2 + 1 };
    cufftHandle forward_plan = 0;
    cufftHandle inverse_plan = 0;
    cufftReal host_input[kLength * kBatch];
    cufftReal host_inverse[kLength * kBatch];
    cufftComplex host_spectrum[kSpectrumLength * kBatch];
    cufftReal *device_input = NULL;
    cufftReal *device_inverse = NULL;
    cufftComplex *device_spectrum = NULL;
    void *forward_workspace = NULL;
    void *inverse_workspace = NULL;
    size_t forward_size = SIZE_MAX;
    size_t inverse_size = SIZE_MAX;
    const size_t expected_size =
        2u * (size_t)kLength * (size_t)kBatch * sizeof(cufftComplex) +
        (size_t)kLength * (size_t)kBatch * sizeof(cufftReal);
    int passed = 0;

    for (int index = 0; index < kLength * kBatch; ++index)
        host_input[index] = (cufftReal)((index * 7) % 11 - 5) * 0.25f;
    CHECK_CUFFT(make_manual_plan(&forward_plan, kLength, kBatch, CUDA_R_32F,
                                CUDA_C_32F, CUDA_C_32F, &forward_size));
    CHECK_CUFFT(make_manual_plan(&inverse_plan, kLength, kBatch, CUDA_C_32F,
                                CUDA_R_32F, CUDA_C_32F, &inverse_size));
    REQUIRE(forward_size == expected_size && inverse_size == expected_size,
            "R2C/C2R workspace size mismatch: %zu/%zu, expected %zu",
            forward_size, inverse_size, expected_size);
    CHECK_CUDA(cudaMalloc((void **)&device_input, sizeof(host_input)));
    CHECK_CUDA(cudaMalloc((void **)&device_spectrum, sizeof(host_spectrum)));
    CHECK_CUDA(cudaMalloc((void **)&device_inverse, sizeof(host_inverse)));
    CHECK_CUDA(cudaMalloc(&forward_workspace, forward_size));
    CHECK_CUDA(cudaMalloc(&inverse_workspace, inverse_size));
    CHECK_CUDA(cudaMemcpy(device_input, host_input, sizeof(host_input),
                          cudaMemcpyHostToDevice));
    CHECK_CUFFT(cufftSetWorkArea(forward_plan, forward_workspace));
    CHECK_CUFFT(cufftSetWorkArea(inverse_plan, inverse_workspace));
    CHECK_CUFFT(cufftXtExec(forward_plan, device_input, device_spectrum,
                            CUFFT_FORWARD));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(host_spectrum, device_spectrum,
                          sizeof(host_spectrum), cudaMemcpyDeviceToHost));
    for (int batch = 0; batch < kBatch; ++batch) {
        for (int k = 0; k < kSpectrumLength; ++k) {
            double real = 0.0;
            double imaginary = 0.0;
            for (int j = 0; j < kLength; ++j) {
                const double angle = -6.2831853071795864769 *
                    (double)j * (double)k / (double)kLength;
                const double value = host_input[batch * kLength + j];
                real += value * cos(angle);
                imaginary += value * sin(angle);
            }
            const cufftComplex actual = host_spectrum[
                batch * kSpectrumLength + k];
            REQUIRE(fabs(actual.x - real) < 1.0e-4 &&
                        fabs(actual.y - imaginary) < 1.0e-4,
                    "R2C batch %d bin %d differs from CPU DFT", batch, k);
        }
    }
    CHECK_CUFFT(cufftXtExec(inverse_plan, device_spectrum, device_inverse,
                            CUFFT_INVERSE));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(host_inverse, device_inverse, sizeof(host_inverse),
                          cudaMemcpyDeviceToHost));
    for (int index = 0; index < kLength * kBatch; ++index)
        REQUIRE(fabsf(host_inverse[index] -
                      host_input[index] * (float)kLength) < 2.0e-4f,
                "C2R output %d is not the unnormalized inverse", index);
    passed = 1;

cleanup:
    if (inverse_workspace)
        (void)cudaFree(inverse_workspace);
    if (forward_workspace)
        (void)cudaFree(forward_workspace);
    if (device_inverse)
        (void)cudaFree(device_inverse);
    if (device_spectrum)
        (void)cudaFree(device_spectrum);
    if (device_input)
        (void)cudaFree(device_input);
    if (inverse_plan)
        (void)cufftDestroy(inverse_plan);
    if (forward_plan)
        (void)cufftDestroy(forward_plan);
    return passed;
}

static int run_manual_c2c_double(void)
{
    enum { kLength = 4 };
    cufftHandle plan = 0;
    cufftDoubleComplex host_input[kLength];
    cufftDoubleComplex host_output[kLength];
    cufftDoubleComplex *device_input = NULL;
    cufftDoubleComplex *device_output = NULL;
    void *device_workspace = NULL;
    size_t work_size = SIZE_MAX;
    const size_t expected_work_size =
        2u * (size_t)kLength * sizeof(cufftDoubleComplex);
    const size_t allocation_size = expected_work_size + 16u;
    int passed = 0;

    for (int index = 0; index < kLength; ++index)
        host_input[index] = (cufftDoubleComplex){(double)(index - 2) * 0.5,
                                                  (double)(index * 2 - 1) * 0.25};
    CHECK_CUFFT(make_manual_plan(&plan, kLength, 1, CUDA_C_64F, CUDA_C_64F,
                                CUDA_C_64F, &work_size));
    REQUIRE(work_size == expected_work_size,
            "FP64 C2C workspace is %zu; expected %zu", work_size,
            expected_work_size);
    CHECK_CUDA(cudaMalloc((void **)&device_input, sizeof(host_input)));
    CHECK_CUDA(cudaMalloc((void **)&device_output, sizeof(host_output)));
    CHECK_CUDA(cudaMalloc(&device_workspace, allocation_size));
    CHECK_CUDA(cudaMemcpy(device_input, host_input, sizeof(host_input),
                          cudaMemcpyHostToDevice));
    REQUIRE(cufftSetWorkArea(plan, (unsigned char *)device_workspace + 8u) ==
                CUFFT_INVALID_VALUE,
            "FP64 work area must satisfy cufftDoubleComplex alignment");
    REQUIRE(cufftSetWorkArea(plan, (unsigned char *)device_workspace + 32u) ==
                CUFFT_INVALID_VALUE,
            "undersized FP64 work area must be rejected");
    CHECK_CUFFT(cufftSetWorkArea(plan, (unsigned char *)device_workspace + 16u));
    CHECK_CUFFT(cufftSetWorkArea(plan, device_workspace));
    CHECK_CUFFT(cufftXtExec(plan, device_input, device_output, CUFFT_FORWARD));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(host_output, device_output, sizeof(host_output),
                          cudaMemcpyDeviceToHost));
    for (int k = 0; k < kLength; ++k) {
        double real = 0.0;
        double imaginary = 0.0;
        for (int j = 0; j < kLength; ++j) {
            const double angle = -6.2831853071795864769 *
                (double)j * (double)k / (double)kLength;
            const cufftDoubleComplex value = host_input[j];
            real += value.x * cos(angle) - value.y * sin(angle);
            imaginary += value.x * sin(angle) + value.y * cos(angle);
        }
        REQUIRE(fabs(host_output[k].x - real) < 1.0e-10 &&
                    fabs(host_output[k].y - imaginary) < 1.0e-10,
                "FP64 C2C bin %d differs from CPU DFT", k);
    }
    passed = 1;

cleanup:
    if (device_workspace)
        (void)cudaFree(device_workspace);
    if (device_output)
        (void)cudaFree(device_output);
    if (device_input)
        (void)cudaFree(device_input);
    if (plan)
        (void)cufftDestroy(plan);
    return passed;
}

static int run_capture_workspace_rebind(void)
{
    enum { kLength = 8 };
    cufftHandle plan = 0;
    cudaStream_t stream = NULL;
    cudaGraph_t graph = NULL;
    cudaGraphExec_t graph_exec = NULL;
    cufftComplex host_input[kLength];
    cufftComplex host_internal_output[kLength];
    cufftComplex host_external_output[kLength];
    cufftComplex *device_input = NULL;
    cufftComplex *device_internal_output = NULL;
    cufftComplex *device_external_output = NULL;
    void *device_workspace = NULL;
    int capture_started = 0;
    int passed = 0;

    for (int index = 0; index < kLength; ++index)
        host_input[index] = (cufftComplex){(float)(index - 3) * 0.5f,
                                           (float)(2 - index) * 0.25f};
    CHECK_CUFFT(cufftPlan1d(&plan, kLength, CUFFT_C2C, 1));
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK_CUFFT(cufftSetStream(plan, stream));
    CHECK_CUDA(cudaMalloc((void **)&device_input, sizeof(host_input)));
    CHECK_CUDA(cudaMalloc((void **)&device_internal_output,
                          sizeof(host_internal_output)));
    CHECK_CUDA(cudaMalloc((void **)&device_external_output,
                          sizeof(host_external_output)));
    CHECK_CUDA(cudaMalloc(&device_workspace,
                          2u * sizeof(host_input)));
    CHECK_CUDA(cudaMemcpy(device_input, host_input, sizeof(host_input),
                          cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    capture_started = 1;
    CHECK_CUFFT(cufftXtExec(plan, device_input, device_internal_output,
                            CUFFT_FORWARD));
    /* Rebinding must not synchronize the capturing stream or free scratch
     * already referenced by the captured first execution. */
    CHECK_CUFFT(cufftSetWorkArea(plan, device_workspace));
    CHECK_CUFFT(cufftXtExec(plan, device_input, device_external_output,
                            CUFFT_FORWARD));
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    capture_started = 0;
    CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, 0));
    CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(host_internal_output, device_internal_output,
                          sizeof(host_internal_output), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(host_external_output, device_external_output,
                          sizeof(host_external_output), cudaMemcpyDeviceToHost));

    for (int k = 0; k < kLength; ++k) {
        double expected_real = 0.0;
        double expected_imaginary = 0.0;
        for (int j = 0; j < kLength; ++j) {
            const double angle = -6.2831853071795864769 *
                (double)j * (double)k / (double)kLength;
            const cufftComplex value = host_input[j];
            expected_real += value.x * cos(angle) - value.y * sin(angle);
            expected_imaginary += value.x * sin(angle) + value.y * cos(angle);
        }
        REQUIRE(fabs(host_internal_output[k].x - expected_real) < 1.0e-4 &&
                    fabs(host_internal_output[k].y - expected_imaginary) <
                        1.0e-4 &&
                    fabs(host_external_output[k].x - expected_real) < 1.0e-4 &&
                    fabs(host_external_output[k].y - expected_imaginary) <
                        1.0e-4,
                "captured C2C bin %d differs after workspace rebind", k);
    }
    passed = 1;

cleanup:
    if (capture_started && stream) {
        cudaGraph_t discarded_graph = NULL;
        (void)cudaStreamEndCapture(stream, &discarded_graph);
        if (discarded_graph)
            (void)cudaGraphDestroy(discarded_graph);
    }
    if (graph_exec)
        (void)cudaGraphExecDestroy(graph_exec);
    if (graph)
        (void)cudaGraphDestroy(graph);
    if (plan)
        (void)cufftDestroy(plan);
    if (device_workspace)
        (void)cudaFree(device_workspace);
    if (device_external_output)
        (void)cudaFree(device_external_output);
    if (device_internal_output)
        (void)cudaFree(device_internal_output);
    if (device_input)
        (void)cudaFree(device_input);
    if (stream)
        (void)cudaStreamDestroy(stream);
    return passed;
}

static int run_unsupported_types(void)
{
    cufftHandle plan = 0;
    long long int length = 8;
    size_t work_size = SIZE_MAX;
    int passed = 0;
    CHECK_CUFFT(cufftCreate(&plan));
    CHECK_CUFFT(cufftSetAutoAllocation(plan, 0));
    REQUIRE(cufftXtMakePlanMany(plan, 1, &length, NULL, 1, 1, CUDA_R_16F,
                                NULL, 1, 1, CUDA_C_16F, 1, &work_size,
                                CUDA_C_16F) == CUFFT_NOT_SUPPORTED,
            "valid half-precision Xt type tuple must be explicitly unsupported");
    REQUIRE(work_size == 0,
            "rejected half plan should not leave a workspace size");
    passed = 1;

cleanup:
    if (plan)
        (void)cufftDestroy(plan);
    return passed;
}

int main(void)
{
    if (!run_unit_complex() || !run_manual_c2c() || !run_manual_real() ||
        !run_manual_c2c_double() || !run_capture_workspace_rebind() ||
        !run_unsupported_types())
        return 1;
    puts("PASS cuFFT Xt work areas, FP32/FP64 transforms, and graph capture");
    return 0;
}
