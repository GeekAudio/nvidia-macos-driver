#include <cufft.h>
#include <cufftXt.h>
#include <cuda_runtime_api.h>

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    kX = 2,
    kY = 3,
    kZ = 4,
    kVolume = kX * kY * kZ,
    kBatch = 2,
    kGuard = 1,
    kWorkspaceGuard = 64
};

static const double kSentinel = -913.25;
static const unsigned char kWorkspaceSentinel = 0xa5;

static int check_cuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess)
        return 1;
    fprintf(stderr, "%s failed: %s (%d)\n", operation,
            cudaGetErrorString(status), (int)status);
    return 0;
}

static int check_cufft(cufftResult status, const char *operation)
{
    if (status == CUFFT_SUCCESS)
        return 1;
    fprintf(stderr, "%s failed: cuFFT status %d\n", operation,
            (int)status);
    return 0;
}

static cufftDoubleComplex sample_value(int batch, int index)
{
    return (cufftDoubleComplex){(double)((batch + 2 * index) % 7 - 3),
                          (double)((2 * batch + 3 * index) % 9 - 4)};
}

static size_t offset_3d(int batch, int x, int y, int z)
{
    return (size_t)batch * kVolume +
           ((size_t)x * kY + (size_t)y) * kZ + (size_t)z;
}

static void reference_dft(const cufftDoubleComplex *input, cufftDoubleComplex *output,
                          int batch_count, int direction)
{
    const double sign = direction == CUFFT_FORWARD ? -1.0 : 1.0;
    const double tau = 6.283185307179586476925286766559;
    for (int batch = 0; batch < batch_count; ++batch) {
        for (int kx = 0; kx < kX; ++kx) {
            for (int ky = 0; ky < kY; ++ky) {
                for (int kz = 0; kz < kZ; ++kz) {
                    double sum_real = 0.0;
                    double sum_imaginary = 0.0;
                    for (int x = 0; x < kX; ++x) {
                        for (int y = 0; y < kY; ++y) {
                            for (int z = 0; z < kZ; ++z) {
                                double phase = (double)kx * x / kX +
                                               (double)ky * y / kY +
                                               (double)kz * z / kZ;
                                double angle = sign * tau * phase;
                                cufftDoubleComplex value =
                                    input[offset_3d(batch, x, y, z)];
                                double cosine = cos(angle);
                                double sine = sin(angle);
                                sum_real += (double)value.x * cosine -
                                            (double)value.y * sine;
                                sum_imaginary += (double)value.x * sine +
                                                 (double)value.y * cosine;
                            }
                        }
                    }
                    const size_t output_index = offset_3d(batch, kx, ky, kz);
                    output[output_index] = (cufftDoubleComplex){
                        (double)sum_real, (double)sum_imaginary};
                }
            }
        }
    }
}

static int compare_values(const cufftDoubleComplex *actual,
                          const cufftDoubleComplex *expected,
                          size_t count, double scale)
{
    for (size_t index = 0; index < count; ++index) {
        const double expected_real = expected[index].x * scale;
        const double expected_imaginary = expected[index].y * scale;
        if (fabs(actual[index].x - expected_real) > 1.0e-9 ||
            fabs(actual[index].y - expected_imaginary) > 1.0e-9) {
            fprintf(stderr,
                    "rank-3 Z2Z mismatch at %zu: (%g,%g) expected (%g,%g)\n",
                    index, actual[index].x, actual[index].y,
                    expected_real, expected_imaginary);
            return 0;
        }
    }
    return 1;
}

enum PlanRoute { PLAN_3D, MAKE_PLAN_3D, XT_MAKE_PLAN_MANY };

static int run_plan3d(enum PlanRoute route)
{
    cufftHandle plan = 0;
    cudaStream_t stream = NULL;
    cudaGraph_t graph = NULL;
    cudaGraphExec_t executable = NULL;
    cufftDoubleComplex *host_input = NULL, *host_output = NULL;
    cufftDoubleComplex *host_reference = NULL;
    cufftDoubleComplex *device_input = NULL, *device_output = NULL;
    const size_t count = (size_t)kVolume;
    const size_t span = count + 2u * kGuard;
    int passed = 0;

    host_input = malloc(span * sizeof(*host_input));
    host_output = malloc(span * sizeof(*host_output));
    host_reference = malloc(count * sizeof(*host_reference));
    if (!host_input || !host_output || !host_reference)
        goto cleanup;
    for (size_t index = 0; index < span; ++index) {
        host_input[index] = (cufftDoubleComplex){kSentinel, kSentinel};
        host_output[index] = (cufftDoubleComplex){kSentinel, kSentinel};
    }
    for (int index = 0; index < kVolume; ++index)
        host_input[kGuard + (size_t)index] = sample_value(0, index);

    if (!check_cuda(cudaMalloc((void **)&device_input,
                               span * sizeof(*device_input)),
                    "cudaMalloc Plan3d input") ||
        !check_cuda(cudaMalloc((void **)&device_output,
                               span * sizeof(*device_output)),
                    "cudaMalloc Plan3d output") ||
        !check_cuda(cudaMemcpy(device_input, host_input,
                               span * sizeof(*device_input),
                               cudaMemcpyHostToDevice),
                    "initialize Plan3d input") ||
        !check_cuda(cudaMemcpy(device_output, host_output,
                               span * sizeof(*device_output),
                               cudaMemcpyHostToDevice),
                    "initialize Plan3d output"))
        goto cleanup;
    const char *route_name = "cufftPlan3d";
    if (route != PLAN_3D) {
        size_t size = 0;
        long long dimensions[] = {kX, kY, kZ};
        if (!check_cufft(cufftCreate(&plan), "create MakePlan3d handle") ||
            !check_cufft(cufftGetSize3d(plan, kX, kY, kZ, CUFFT_Z2Z, &size),
                         "cufftGetSize3d") ||
            size != 3 * count * sizeof(cufftDoubleComplex))
            goto cleanup;
        route_name = route == MAKE_PLAN_3D ? "cufftMakePlan3d" : "cufftXtMakePlanMany";
        const cufftResult status = route == MAKE_PLAN_3D
            ? cufftMakePlan3d(plan, kX, kY, kZ, CUFFT_Z2Z, &size)
            : cufftXtMakePlanMany(plan, 3, dimensions, NULL, 1, 1, CUDA_C_64F,
                                  NULL, 1, 1, CUDA_C_64F, 1, &size, CUDA_C_64F);
        if (!check_cufft(status, route_name) ||
            size != 3 * count * sizeof(cufftDoubleComplex))
            goto cleanup;
    } else if (!check_cufft(cufftPlan3d(&plan, kX, kY, kZ, CUFFT_Z2Z),
                            "cufftPlan3d Z2Z")) {
        goto cleanup;
    }

    reference_dft(host_input + kGuard, host_reference, 1, CUFFT_FORWARD);
    if (!check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                    "create Plan3d stream") ||
        !check_cufft(cufftSetStream(plan, stream), "set Plan3d stream") ||
        !check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                    "capture Plan3d forward"))
        goto cleanup;
    const cufftResult forward = route == XT_MAKE_PLAN_MANY
        ? cufftXtExec(plan, device_input + kGuard, device_output + kGuard, CUFFT_FORWARD)
        : cufftExecZ2Z(plan, device_input + kGuard, device_output + kGuard, CUFFT_FORWARD);
    if (!check_cufft(forward, "Plan3d forward") ||
        !check_cuda(cudaStreamEndCapture(stream, &graph), "end Plan3d capture") ||
        !check_cuda(cudaGraphInstantiate(&executable, graph, 0), "instantiate Plan3d graph") ||
        !check_cuda(cudaGraphLaunch(executable, stream), "replay Plan3d forward") ||
        !check_cuda(cudaStreamSynchronize(stream), "synchronize Plan3d forward") ||
        !check_cuda(cudaMemcpy(host_output, device_output,
                               span * sizeof(*device_output),
                               cudaMemcpyDeviceToHost),
                    "copy Plan3d output") ||
        !compare_values(host_output + kGuard, host_reference, count, 1.0))
        goto cleanup;
    if (host_output[0].x != kSentinel || host_output[span - 1].x != kSentinel) {
        fputs("Plan3d forward changed an output guard\n", stderr);
        goto cleanup;
    }

    if (!check_cufft(cufftExecZ2Z(plan, device_output + kGuard,
                                  device_output + kGuard, CUFFT_INVERSE),
                     "Plan3d in-place inverse") ||
        !check_cuda(cudaStreamSynchronize(stream), "synchronize Plan3d inverse") ||
        !check_cuda(cudaMemcpy(host_output, device_output,
                               span * sizeof(*device_output),
                               cudaMemcpyDeviceToHost),
                    "copy Plan3d inverse") ||
        !compare_values(host_output + kGuard, host_input + kGuard, count,
                        (double)kVolume))
        goto cleanup;
    printf("PASS %s packed FP64 Z2Z, CUDA Graph replay, CPU DFT and in-place inverse\n",
           route_name);
    passed = 1;

cleanup:
    if (executable)
        (void)cudaGraphExecDestroy(executable);
    if (graph)
        (void)cudaGraphDestroy(graph);
    if (plan)
        (void)cufftDestroy(plan);
    if (stream)
        (void)cudaStreamDestroy(stream);
    if (device_input)
        (void)cudaFree(device_input);
    if (device_output)
        (void)cudaFree(device_output);
    free(host_input);
    free(host_output);
    free(host_reference);
    return passed;
}

static int run_plan_many(void)
{
    cufftHandle plan = 0;
    cufftHandle wide_plan = 0;
    cufftDoubleComplex *host_input = NULL, *host_output = NULL;
    cufftDoubleComplex *host_reference = NULL;
    unsigned char *host_workspace = NULL;
    cufftDoubleComplex *device_input = NULL, *device_output = NULL;
    unsigned char *device_workspace = NULL;
    const size_t count = (size_t)kBatch * kVolume;
    const size_t span = count + 2u * kGuard;
    size_t work_size = SIZE_MAX, queried_size = SIZE_MAX;
    int dimensions[] = {kX, kY, kZ};
    int ignored_embed[] = {0, -1, INT_MAX};
    long long int dimensions64[] = {kX, kY, kZ};
    long long int ignored_embed64[] = {0, -1, LLONG_MAX};
    int passed = 0;

    host_input = malloc(span * sizeof(*host_input));
    host_output = malloc(span * sizeof(*host_output));
    host_reference = malloc(count * sizeof(*host_reference));
    if (!host_input || !host_output || !host_reference)
        goto cleanup;
    for (size_t index = 0; index < span; ++index) {
        host_input[index] = (cufftDoubleComplex){kSentinel, kSentinel};
        host_output[index] = (cufftDoubleComplex){kSentinel, kSentinel};
    }
    for (int batch = 0; batch < kBatch; ++batch)
        for (int index = 0; index < kVolume; ++index)
            host_input[kGuard + (size_t)batch * kVolume + (size_t)index] =
                sample_value(batch, index);

    if (!check_cuda(cudaMalloc((void **)&device_input,
                               span * sizeof(*device_input)),
                    "cudaMalloc PlanMany input") ||
        !check_cuda(cudaMalloc((void **)&device_output,
                               span * sizeof(*device_output)),
                    "cudaMalloc PlanMany output") ||
        !check_cuda(cudaMemcpy(device_input, host_input,
                               span * sizeof(*device_input),
                               cudaMemcpyHostToDevice),
                    "initialize PlanMany input") ||
        !check_cuda(cudaMemcpy(device_output, host_output,
                               span * sizeof(*device_output),
                               cudaMemcpyHostToDevice),
                    "initialize PlanMany output") ||
        !check_cufft(cufftCreate(&plan), "cufftCreate PlanMany") ||
        !check_cufft(cufftSetAutoAllocation(plan, 0),
                     "disable PlanMany auto allocation"))
        goto cleanup;

    size_t invalid_size = SIZE_MAX;
    int oversized_dimensions[] = {65536, 65536, 1};
    if (cufftMakePlanMany(plan, 3, oversized_dimensions,
                          NULL, INT_MIN, INT_MAX, NULL, INT_MIN, INT_MAX,
                          CUFFT_Z2Z, 1, &invalid_size) != CUFFT_INVALID_SIZE ||
        invalid_size != 0) {
        fputs("rank-3 MakePlanMany did not reject overflowing volume\n",
              stderr);
        goto cleanup;
    }
    if (!check_cufft(cufftGetSizeMany(
                         plan, 3, dimensions, NULL, INT_MIN, INT_MAX,
                         NULL, INT_MIN, INT_MAX, CUFFT_Z2Z, kBatch,
                         &queried_size),
                     "rank-3 GetSizeMany") ||
        queried_size != 3u * count * sizeof(cufftDoubleComplex)) {
        fputs("rank-3 GetSizeMany returned the wrong workspace size\n",
              stderr);
        goto cleanup;
    }
    size_t one_embed_query = SIZE_MAX;
    if (!check_cufft(cufftGetSizeMany(
                         plan, 3, dimensions, ignored_embed, INT_MIN, INT_MAX,
                         NULL, INT_MIN, INT_MAX, CUFFT_Z2Z, kBatch,
                         &one_embed_query),
                     "rank-3 GetSizeMany with only inembed") ||
        one_embed_query != queried_size ||
        !check_cufft(cufftGetSizeMany(
                         plan, 3, dimensions, NULL, INT_MIN, INT_MAX,
                         ignored_embed, INT_MIN, INT_MAX, CUFFT_Z2Z, kBatch,
                         &one_embed_query),
                     "rank-3 GetSizeMany with only onembed") ||
        one_embed_query != queried_size) {
        fputs("rank-3 size query did not ignore a lone embed array\n", stderr);
        goto cleanup;
    }
    if (!check_cufft(cufftCreate(&wide_plan), "cufftCreate rank-3 64-bit") ||
        !check_cufft(cufftSetAutoAllocation(wide_plan, 0),
                     "disable rank-3 64-bit auto allocation"))
        goto cleanup;
    size_t wide_query = SIZE_MAX, wide_work_size = SIZE_MAX;
    if (!check_cufft(cufftGetSizeMany64(
                         wide_plan, 3, dimensions64, ignored_embed64,
                         LLONG_MIN, LLONG_MAX, NULL, LLONG_MIN, LLONG_MAX,
                         CUFFT_Z2Z, kBatch, &wide_query),
                     "rank-3 GetSizeMany64 with only inembed") ||
        wide_query != queried_size ||
        !check_cufft(cufftMakePlanMany64(
                         wide_plan, 3, dimensions64, ignored_embed64,
                         LLONG_MIN, LLONG_MAX, NULL, LLONG_MIN, LLONG_MAX,
                         CUFFT_Z2Z, kBatch, &wide_work_size),
                     "rank-3 MakePlanMany64 with only inembed") ||
        wide_work_size != queried_size) {
        fputs("rank-3 64-bit planning/query disagrees with packed Z2Z size\n",
              stderr);
        goto cleanup;
    }
    if (!check_cufft(cufftDestroy(wide_plan), "destroy rank-3 64-bit plan"))
        goto cleanup;
    wide_plan = 0;
    if (!check_cufft(cufftMakePlanMany(
                         plan, 3, dimensions, ignored_embed, INT_MIN, INT_MAX,
                         NULL, INT_MIN, INT_MAX, CUFFT_Z2Z, kBatch,
                         &work_size),
                     "rank-3 MakePlanMany Z2Z") ||
        work_size != queried_size) {
        fputs("rank-3 plan and workspace query sizes differ\n", stderr);
        goto cleanup;
    }
    if (!check_cufft(cufftGetSize(plan, &queried_size),
                     "rank-3 cufftGetSize") || queried_size != work_size)
        goto cleanup;

    const size_t workspace_allocation = work_size + kWorkspaceGuard;
    host_workspace = malloc(workspace_allocation);
    if (!host_workspace)
        goto cleanup;
    memset(host_workspace, kWorkspaceSentinel, workspace_allocation);
    if (!check_cuda(cudaMalloc((void **)&device_workspace,
                               workspace_allocation),
                    "cudaMalloc rank-3 workspace") ||
        !check_cuda(cudaMemcpy(device_workspace, host_workspace,
                               workspace_allocation, cudaMemcpyHostToDevice),
                    "initialize rank-3 workspace") ||
        !check_cufft(cufftSetWorkArea(plan, device_workspace),
                     "set rank-3 caller workspace"))
        goto cleanup;

    reference_dft(host_input + kGuard, host_reference, kBatch, CUFFT_FORWARD);
    if (!check_cufft(cufftExecZ2Z(plan, device_input + kGuard,
                                  device_output + kGuard, CUFFT_FORWARD),
                     "rank-3 forward") ||
        !check_cuda(cudaDeviceSynchronize(), "synchronize rank-3 forward") ||
        !check_cuda(cudaMemcpy(host_output, device_output,
                               span * sizeof(*device_output),
                               cudaMemcpyDeviceToHost),
                    "copy rank-3 output") ||
        !check_cuda(cudaMemcpy(host_workspace, device_workspace,
                               workspace_allocation, cudaMemcpyDeviceToHost),
                    "inspect rank-3 workspace") ||
        !compare_values(host_output + kGuard, host_reference, count, 1.0))
        goto cleanup;

    bool workspace_written = false;
    for (size_t index = 0; index < work_size; ++index)
        workspace_written |= host_workspace[index] != kWorkspaceSentinel;
    if (!workspace_written) {
        fputs("rank-3 FFT did not use caller-owned workspace\n", stderr);
        goto cleanup;
    }
    for (size_t index = work_size; index < workspace_allocation; ++index) {
        if (host_workspace[index] != kWorkspaceSentinel) {
            fputs("rank-3 FFT wrote beyond caller-owned workspace\n", stderr);
            goto cleanup;
        }
    }
    if (host_output[0].x != kSentinel || host_output[span - 1].x != kSentinel) {
        fputs("rank-3 FFT changed an output guard\n", stderr);
        goto cleanup;
    }

    if (!check_cufft(cufftExecZ2Z(plan, device_output + kGuard,
                                  device_input + kGuard, CUFFT_INVERSE),
                     "rank-3 inverse") ||
        !check_cuda(cudaDeviceSynchronize(), "synchronize rank-3 inverse") ||
        !check_cuda(cudaMemcpy(host_input, device_input,
                               span * sizeof(*device_input),
                               cudaMemcpyDeviceToHost),
                    "copy rank-3 inverse"))
        goto cleanup;
    for (size_t index = 0; index < count; ++index) {
        cufftDoubleComplex actual = host_input[kGuard + index];
        cufftDoubleComplex original = sample_value((int)(index / kVolume),
                                             (int)(index % kVolume));
        if (fabs(actual.x - original.x * (double)kVolume) > 1.0e-9 ||
            fabs(actual.y - original.y * (double)kVolume) > 1.0e-9) {
            fputs("rank-3 inverse normalization differs from cuFFT\n", stderr);
            goto cleanup;
        }
    }
    if (host_input[0].x != kSentinel || host_input[span - 1].x != kSentinel) {
        fputs("rank-3 inverse changed an input guard\n", stderr);
        goto cleanup;
    }
    puts("PASS rank-3 PlanMany/GetSize, caller workspace, overflow and CPU DFT");
    passed = 1;

cleanup:
    if (plan)
        (void)cufftDestroy(plan);
    if (wide_plan)
        (void)cufftDestroy(wide_plan);
    if (device_input)
        (void)cudaFree(device_input);
    if (device_output)
        (void)cudaFree(device_output);
    if (device_workspace)
        (void)cudaFree(device_workspace);
    free(host_input);
    free(host_output);
    free(host_reference);
    free(host_workspace);
    return passed;
}

int main(void)
{
    cufftHandle invalid_plan = -1;
    const int oversized_dimensions[] = {65536, 65536, 1};
    if (cufftPlan3d(&invalid_plan, oversized_dimensions[0],
                    oversized_dimensions[1], oversized_dimensions[2],
                    CUFFT_Z2Z) != CUFFT_INVALID_SIZE || invalid_plan != 0) {
        fputs("cufftPlan3d did not reject an overflowing volume\n", stderr);
        return 1;
    }
    if (!run_plan3d(PLAN_3D) || !run_plan3d(MAKE_PLAN_3D) ||
        !run_plan3d(XT_MAKE_PLAN_MANY) || !run_plan_many())
        return 1;
    return 0;
}
