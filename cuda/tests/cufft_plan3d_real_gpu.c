#include <cufft.h>
#include <cufftXt.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    kX = 2,
    kY = 3,
    kGuard = 1,
    kWorkspaceGuard = 64
};

static const float kSentinel = -913.25f;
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

static size_t volume_index(int batch, int x, int y, int z, int depth)
{
    return (((size_t)batch * kX + (size_t)x) * kY + (size_t)y) *
        (size_t)depth + (size_t)z;
}

static float sample_value(int batch, int x, int y, int z)
{
    return (float)(0.25 * (double)(batch * 17 + x * 7 + y * 3 + z) +
                   sin(0.3 * (double)(x + 2 * y + z)));
}

static void reference_packed_dft(const float *input,
                                 cufftComplex *packed,
                                 int depth, int batch_count)
{
    const int packed_depth = depth / 2 + 1;
    const double tau = 6.283185307179586476925286766559;
    for (int batch = 0; batch < batch_count; ++batch)
        for (int kx = 0; kx < kX; ++kx)
            for (int ky = 0; ky < kY; ++ky)
                for (int kz = 0; kz < packed_depth; ++kz) {
                    double real = 0.0;
                    double imaginary = 0.0;
                    for (int x = 0; x < kX; ++x)
                        for (int y = 0; y < kY; ++y)
                            for (int z = 0; z < depth; ++z) {
                                const double phase =
                                    (double)kx * (double)x / kX +
                                    (double)ky * (double)y / kY +
                                    (double)kz * (double)z / depth;
                                const double angle = -tau * phase;
                                const double value = input[
                                    volume_index(batch, x, y, z, depth)];
                                real += value * cos(angle);
                                imaginary += value * sin(angle);
                            }
                    packed[volume_index(batch, kx, ky, kz, packed_depth)] =
                        (cufftComplex){(float)real, (float)imaginary};
                }
}

static int compare_packed(const cufftComplex *actual,
                          const cufftComplex *expected,
                          size_t count)
{
    for (size_t index = 0; index < count; ++index) {
        if (!(fabs((double)actual[index].x - expected[index].x) <= 1.0e-3) ||
            !(fabs((double)actual[index].y - expected[index].y) <= 1.0e-3)) {
            fprintf(stderr,
                    "rank-3 R2C mismatch at %zu: (%g,%g) expected (%g,%g)\n",
                    index, actual[index].x, actual[index].y,
                    expected[index].x, expected[index].y);
            return 0;
        }
    }
    return 1;
}

static int run_case(int depth, int batch_count)
{
    const int packed_depth = depth / 2 + 1;
    const int volume = kX * kY * depth;
    const int packed_volume = kX * kY * packed_depth;
    const size_t real_count = (size_t)volume * (size_t)batch_count;
    const size_t packed_count = (size_t)packed_volume * (size_t)batch_count;
    const size_t real_span = real_count + 2u * kGuard;
    const size_t packed_span = packed_count + 2u * kGuard;
    const size_t workspace_bytes =
        real_count * (3u * sizeof(cufftComplex) + sizeof(cufftReal));
    const size_t workspace_span = workspace_bytes + kWorkspaceGuard;
    const int dimensions[] = {kX, kY, depth};
    const int forward_embed[] = {kX, kY, depth};
    const int packed_embed[] = {kX, kY, packed_depth};
    long long wide_dimensions[] = {kX, kY, depth};
    long long wide_forward_embed[] = {kX, kY, depth};
    long long wide_packed_embed[] = {kX, kY, packed_depth};

    cufftHandle forward_plan = 0;
    cufftHandle inverse_plan = 0;
    cudaStream_t stream = NULL;
    cudaGraph_t forward_graph = NULL;
    cudaGraph_t inverse_graph = NULL;
    cudaGraphExec_t forward_executable = NULL;
    cudaGraphExec_t inverse_executable = NULL;
    float *host_real = NULL;
    cufftComplex *host_packed = NULL;
    cufftComplex *host_reference = NULL;
    float *host_inverse = NULL;
    unsigned char *host_workspace = NULL;
    float *device_real = NULL;
    cufftComplex *device_packed = NULL;
    float *device_inverse = NULL;
    unsigned char *device_workspace = NULL;
    int passed = 0;

    host_real = malloc(real_span * sizeof(*host_real));
    host_packed = malloc(packed_span * sizeof(*host_packed));
    host_reference = malloc(packed_count * sizeof(*host_reference));
    host_inverse = malloc(real_span * sizeof(*host_inverse));
    host_workspace = malloc(workspace_span);
    if (!host_real || !host_packed || !host_reference || !host_inverse ||
        !host_workspace)
        goto cleanup;
    for (size_t index = 0; index < real_span; ++index) {
        host_real[index] = kSentinel;
        host_inverse[index] = kSentinel;
    }
    for (size_t index = 0; index < packed_span; ++index)
        host_packed[index] = (cufftComplex){kSentinel, kSentinel};
    for (int batch = 0; batch < batch_count; ++batch)
        for (int x = 0; x < kX; ++x)
            for (int y = 0; y < kY; ++y)
                for (int z = 0; z < depth; ++z)
                    host_real[kGuard + volume_index(batch, x, y, z, depth)] =
                        sample_value(batch, x, y, z);
    reference_packed_dft(host_real + kGuard, host_reference, depth, batch_count);
    memset(host_workspace, kWorkspaceSentinel, workspace_span);

    if (!check_cuda(cudaMalloc((void **)&device_real,
                               real_span * sizeof(*device_real)),
                    "allocate R2C input") ||
        !check_cuda(cudaMalloc((void **)&device_packed,
                               packed_span * sizeof(*device_packed)),
                    "allocate packed spectrum") ||
        !check_cuda(cudaMalloc((void **)&device_inverse,
                               real_span * sizeof(*device_inverse)),
                    "allocate C2R output") ||
        !check_cuda(cudaMalloc((void **)&device_workspace, workspace_span),
                    "allocate caller workspace") ||
        !check_cuda(cudaMemcpy(device_real, host_real,
                               real_span * sizeof(*device_real),
                               cudaMemcpyHostToDevice),
                    "initialize R2C input") ||
        !check_cuda(cudaMemcpy(device_packed, host_packed,
                               packed_span * sizeof(*device_packed),
                               cudaMemcpyHostToDevice),
                    "initialize packed output") ||
        !check_cuda(cudaMemcpy(device_inverse, host_inverse,
                               real_span * sizeof(*device_inverse),
                               cudaMemcpyHostToDevice),
                    "initialize C2R output") ||
        !check_cuda(cudaMemcpy(device_workspace, host_workspace,
                               workspace_span, cudaMemcpyHostToDevice),
                    "initialize workspace guard"))
        goto cleanup;

    if (batch_count == 1) {
        if (!check_cufft(cufftPlan3d(&forward_plan, kX, kY, depth, CUFFT_R2C),
                         "cufftPlan3d R2C"))
            goto cleanup;
    } else if (!check_cufft(
                   cufftPlanMany(&forward_plan, 3, (int *)dimensions,
                                 (int *)forward_embed, 1, volume,
                                 (int *)packed_embed, 1,
                                 packed_volume, CUFFT_R2C, batch_count),
                   "cufftPlanMany rank-3 R2C")) {
        goto cleanup;
    }

    if (!check_cufft(cufftCreate(&inverse_plan), "create C2R plan") ||
        !check_cufft(cufftSetAutoAllocation(inverse_plan, 0),
                     "disable C2R auto allocation"))
        goto cleanup;
    size_t queried_size = 0;
    size_t make_size = 0;
    if (batch_count == 1) {
        if (!check_cufft(cufftGetSize3d(inverse_plan, kX, kY, depth,
                                        CUFFT_C2R, &queried_size),
                         "cufftGetSize3d C2R") ||
            queried_size != workspace_bytes ||
            !check_cufft(cufftMakePlan3d(inverse_plan, kX, kY, depth,
                                         CUFFT_C2R, &make_size),
                         "cufftMakePlan3d C2R"))
            goto cleanup;
    } else {
        if (!check_cufft(cufftGetSizeMany(
                             inverse_plan, 3, (int *)dimensions,
                             (int *)packed_embed, 1,
                             packed_volume, (int *)forward_embed, 1,
                             volume, CUFFT_C2R, batch_count, &queried_size),
                         "cufftGetSizeMany C2R") ||
            queried_size != workspace_bytes ||
            !check_cufft(cufftXtMakePlanMany(
                             inverse_plan, 3, wide_dimensions,
                             wide_packed_embed, 1,
                             packed_volume, CUDA_C_32F,
                             wide_forward_embed, 1,
                             volume, CUDA_R_32F,
                             batch_count, &make_size, CUDA_C_32F),
                         "cufftXtMakePlanMany C2R"))
            goto cleanup;
    }
    if (make_size != workspace_bytes) {
        fprintf(stderr, "rank-3 workspace %zu, expected %zu\n",
                make_size, workspace_bytes);
        goto cleanup;
    }

    /* Query a different transform on this configured plan, then use the same
     * handle below to prove cufftGetSizeMany leaves it intact. */
    queried_size = 0;
    if (!check_cufft(cufftGetSizeMany(
                         inverse_plan, 3, (int *)dimensions,
                         (int *)forward_embed, 1, volume,
                         (int *)packed_embed, 1, packed_volume,
                         CUFFT_R2C, batch_count, &queried_size),
                     "cufftGetSizeMany R2C on configured C2R plan") ||
        queried_size != workspace_bytes ||
        !check_cufft(cufftSetWorkArea(inverse_plan, device_workspace),
                     "bind caller-owned C2R workspace"))
        goto cleanup;

    if (!check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                    "create cuFFT stream") ||
        !check_cufft(cufftSetStream(forward_plan, stream),
                     "set R2C stream") ||
        !check_cufft(cufftSetStream(inverse_plan, stream),
                     "set C2R stream") ||
        !check_cuda(cudaStreamBeginCapture(stream,
                                          cudaStreamCaptureModeThreadLocal),
                    "begin R2C graph capture"))
        goto cleanup;
    cufftResult status = batch_count == 1
        ? cufftExecR2C(forward_plan, device_real + kGuard,
                       device_packed + kGuard)
        : cufftXtExec(forward_plan, device_real + kGuard,
                      device_packed + kGuard, CUFFT_FORWARD);
    if (!check_cufft(status, "rank-3 R2C forward") ||
        !check_cuda(cudaStreamEndCapture(stream, &forward_graph),
                    "end R2C graph capture") ||
        !check_cuda(cudaGraphInstantiate(&forward_executable, forward_graph,
                                         0),
                    "instantiate R2C graph") ||
        !check_cuda(cudaGraphLaunch(forward_executable, stream),
                    "replay R2C graph") ||
        !check_cuda(cudaGraphLaunch(forward_executable, stream),
                    "replay R2C graph twice") ||
        !check_cuda(cudaStreamSynchronize(stream),
                    "synchronize R2C graph") ||
        !check_cuda(cudaMemcpy(host_packed, device_packed,
                               packed_span * sizeof(*device_packed),
                               cudaMemcpyDeviceToHost),
                    "copy packed spectrum") ||
        !compare_packed(host_packed + kGuard, host_reference, packed_count))
        goto cleanup;
    if (host_packed[0].x != kSentinel ||
        host_packed[packed_span - 1].x != kSentinel ||
        host_real[0] != kSentinel || host_real[real_span - 1] != kSentinel) {
        fputs("rank-3 R2C changed an input or output guard\n", stderr);
        goto cleanup;
    }

    if (!check_cuda(cudaStreamBeginCapture(stream,
                                          cudaStreamCaptureModeThreadLocal),
                    "begin C2R graph capture"))
        goto cleanup;
    status = batch_count == 1
        ? cufftExecC2R(inverse_plan, device_packed + kGuard,
                       device_inverse + kGuard)
        : cufftXtExec(inverse_plan, device_packed + kGuard,
                      device_inverse + kGuard, CUFFT_INVERSE);
    if (!check_cufft(status, "rank-3 C2R inverse") ||
        !check_cuda(cudaStreamEndCapture(stream, &inverse_graph),
                    "end C2R graph capture") ||
        !check_cuda(cudaGraphInstantiate(&inverse_executable, inverse_graph,
                                         0),
                    "instantiate C2R graph") ||
        !check_cuda(cudaGraphLaunch(inverse_executable, stream),
                    "replay C2R graph") ||
        !check_cuda(cudaGraphLaunch(inverse_executable, stream),
                    "replay C2R graph twice") ||
        !check_cuda(cudaStreamSynchronize(stream),
                    "synchronize C2R graph") ||
        !check_cuda(cudaMemcpy(host_inverse, device_inverse,
                               real_span * sizeof(*device_inverse),
                               cudaMemcpyDeviceToHost),
                    "copy inverse real output") ||
        !check_cuda(cudaMemcpy(host_workspace, device_workspace,
                               workspace_span, cudaMemcpyDeviceToHost),
                    "copy workspace guard"))
        goto cleanup;

    for (size_t index = 0; index < real_count; ++index) {
        const float expected = host_real[kGuard + index] * (float)volume;
        if (!(fabs((double)host_inverse[kGuard + index] - expected) <= 1.0e-3)) {
            fprintf(stderr,
                    "rank-3 C2R mismatch at %zu: %g expected %g\n", index,
                    host_inverse[kGuard + index], expected);
            goto cleanup;
        }
    }
    if (host_inverse[0] != kSentinel ||
        host_inverse[real_span - 1] != kSentinel) {
        fputs("rank-3 C2R changed an output guard\n", stderr);
        goto cleanup;
    }
    for (size_t index = workspace_bytes; index < workspace_span; ++index) {
        if (host_workspace[index] != kWorkspaceSentinel) {
            fprintf(stderr, "rank-3 workspace overran guard byte %zu\n", index);
            goto cleanup;
        }
    }
    printf("PASS rank-3 FP32 R2C/C2R %dx%dx%d batch=%d, packed DFT, "
           "caller workspace, size query, and CUDA Graph replay\n",
           kX, kY, depth, batch_count);
    passed = 1;

cleanup:
    if (forward_executable)
        (void)cudaGraphExecDestroy(forward_executable);
    if (inverse_executable)
        (void)cudaGraphExecDestroy(inverse_executable);
    if (forward_graph)
        (void)cudaGraphDestroy(forward_graph);
    if (inverse_graph)
        (void)cudaGraphDestroy(inverse_graph);
    if (forward_plan)
        (void)cufftDestroy(forward_plan);
    if (inverse_plan)
        (void)cufftDestroy(inverse_plan);
    if (stream)
        (void)cudaStreamDestroy(stream);
    if (device_real)
        (void)cudaFree(device_real);
    if (device_packed)
        (void)cudaFree(device_packed);
    if (device_inverse)
        (void)cudaFree(device_inverse);
    if (device_workspace)
        (void)cudaFree(device_workspace);
    free(host_real);
    free(host_packed);
    free(host_reference);
    free(host_inverse);
    free(host_workspace);
    return passed;
}

int main(void)
{
    if (!run_case(5, 1) || !run_case(5, 2) ||
        !run_case(4, 1) || !run_case(4, 2))
        return 1;
    return 0;
}
