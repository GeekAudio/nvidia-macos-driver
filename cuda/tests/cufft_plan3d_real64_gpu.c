#include <cufft.h>
#include <cufftXt.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kX = 2, kY = 3, kGuard = 1, kWorkspaceGuard = 64 };

static const double kSentinel = -913.25;
static const unsigned char kWorkspaceSentinel = 0xa5;

struct layout {
    int z;
    int half_z;
    int batch;
    int volume;
    int packed_volume;
    size_t full_count;
    size_t packed_count;
    size_t workspace_bytes;
};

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

static size_t full_index(const struct layout *layout, int batch,
                         int x, int y, int z)
{
    return (size_t)batch * (size_t)layout->volume +
        ((size_t)x * kY + (size_t)y) * (size_t)layout->z + (size_t)z;
}

static size_t packed_index(const struct layout *layout, int batch,
                           int x, int y, int z)
{
    return (size_t)batch * (size_t)layout->packed_volume +
        ((size_t)x * kY + (size_t)y) * (size_t)layout->half_z + (size_t)z;
}

static double sample_value(int batch, int x, int y, int z)
{
    return 0.375 * (double)(batch * 17 + x * 7 + y * 3 + z) +
           sin(0.19 * (double)(x + 2 * y + 3 * z));
}

static void reference_packed_dft(const struct layout *layout,
                                 const double *input,
                                 cufftDoubleComplex *packed)
{
    const double tau = 6.283185307179586476925286766559;
    for (int batch = 0; batch < layout->batch; ++batch)
        for (int kx = 0; kx < kX; ++kx)
            for (int ky = 0; ky < kY; ++ky)
                for (int kz = 0; kz < layout->half_z; ++kz) {
                    double real = 0.0;
                    double imaginary = 0.0;
                    for (int x = 0; x < kX; ++x)
                        for (int y = 0; y < kY; ++y)
                            for (int z = 0; z < layout->z; ++z) {
                                const double phase =
                                    (double)kx * (double)x / kX +
                                    (double)ky * (double)y / kY +
                                    (double)kz * (double)z / layout->z;
                                const double angle = -tau * phase;
                                const double value = input[full_index(
                                    layout, batch, x, y, z)];
                                real += value * cos(angle);
                                imaginary += value * sin(angle);
                            }
                    packed[packed_index(layout, batch, kx, ky, kz)] =
                        (cufftDoubleComplex){real, imaginary};
                }
}

static int compare_packed(const cufftDoubleComplex *actual,
                          const cufftDoubleComplex *expected,
                          size_t count)
{
    for (size_t index = 0; index < count; ++index) {
        if (fabs(actual[index].x - expected[index].x) > 1.0e-9 ||
            fabs(actual[index].y - expected[index].y) > 1.0e-9) {
            fprintf(stderr,
                    "rank-3 D2Z mismatch at %zu: (%g,%g) expected (%g,%g)\n",
                    index, actual[index].x, actual[index].y,
                    expected[index].x, expected[index].y);
            return 0;
        }
    }
    return 1;
}

static int run_case(int z_size, int batch_count)
{
    struct layout layout = {
        .z = z_size,
        .half_z = z_size / 2 + 1,
        .batch = batch_count,
        .volume = kX * kY * z_size,
        .packed_volume = kX * kY * (z_size / 2 + 1),
        .full_count = (size_t)kX * kY * (size_t)z_size *
                      (size_t)batch_count,
        .packed_count = (size_t)kX * kY * (size_t)(z_size / 2 + 1) *
                        (size_t)batch_count,
        .workspace_bytes = 56u * (size_t)kX * kY * (size_t)z_size *
                           (size_t)batch_count,
    };
    const size_t real_span = layout.full_count + 2u * kGuard;
    const size_t packed_span = layout.packed_count + 2u * kGuard;
    const size_t workspace_span = layout.workspace_bytes + kWorkspaceGuard;
    int dimensions[3] = {kX, kY, z_size};
    int forward_input_embed[3] = {kX, kY, z_size};
    int forward_output_embed[3] = {kX, kY, layout.half_z};
    int inverse_input_embed[3] = {kX, kY, layout.half_z};
    int inverse_output_embed[3] = {kX, kY, z_size};
    long long wide_dimensions[3] = {kX, kY, z_size};
    long long wide_inverse_input_embed[3] = {kX, kY, layout.half_z};
    long long wide_inverse_output_embed[3] = {kX, kY, z_size};

    cufftHandle forward_plan = 0;
    cufftHandle inverse_plan = 0;
    cudaStream_t stream = NULL;
    cudaGraph_t forward_graph = NULL;
    cudaGraph_t inverse_graph = NULL;
    cudaGraphExec_t forward_executable = NULL;
    cudaGraphExec_t inverse_executable = NULL;
    double *host_real = NULL;
    cufftDoubleComplex *host_packed = NULL;
    cufftDoubleComplex *host_reference = NULL;
    double *host_inverse = NULL;
    unsigned char *host_workspace = NULL;
    double *device_real = NULL;
    cufftDoubleComplex *device_packed = NULL;
    double *device_inverse = NULL;
    unsigned char *device_workspace = NULL;
    int passed = 0;

    host_real = malloc(real_span * sizeof(*host_real));
    host_packed = malloc(packed_span * sizeof(*host_packed));
    host_reference = malloc(layout.packed_count * sizeof(*host_reference));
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
        host_packed[index] = (cufftDoubleComplex){kSentinel, kSentinel};
    for (int batch = 0; batch < batch_count; ++batch)
        for (int x = 0; x < kX; ++x)
            for (int y = 0; y < kY; ++y)
                for (int z = 0; z < z_size; ++z)
                    host_real[kGuard + full_index(&layout, batch, x, y, z)] =
                        sample_value(batch, x, y, z);
    reference_packed_dft(&layout, host_real + kGuard, host_reference);
    memset(host_workspace, kWorkspaceSentinel, workspace_span);

    if (!check_cuda(cudaMalloc((void **)&device_real,
                               real_span * sizeof(*device_real)),
                    "allocate D2Z input") ||
        !check_cuda(cudaMalloc((void **)&device_packed,
                               packed_span * sizeof(*device_packed)),
                    "allocate packed FP64 spectrum") ||
        !check_cuda(cudaMalloc((void **)&device_inverse,
                               real_span * sizeof(*device_inverse)),
                    "allocate Z2D output") ||
        !check_cuda(cudaMalloc((void **)&device_workspace, workspace_span),
                    "allocate caller FP64 workspace") ||
        !check_cuda(cudaMemcpy(device_real, host_real,
                               real_span * sizeof(*device_real),
                               cudaMemcpyHostToDevice),
                    "initialize D2Z input") ||
        !check_cuda(cudaMemcpy(device_packed, host_packed,
                               packed_span * sizeof(*device_packed),
                               cudaMemcpyHostToDevice),
                    "initialize packed output") ||
        !check_cuda(cudaMemcpy(device_inverse, host_inverse,
                               real_span * sizeof(*device_inverse),
                               cudaMemcpyHostToDevice),
                    "initialize Z2D output") ||
        !check_cuda(cudaMemcpy(device_workspace, host_workspace,
                               workspace_span, cudaMemcpyHostToDevice),
                    "initialize workspace guard"))
        goto cleanup;

    if (batch_count == 1) {
        if (!check_cufft(cufftPlan3d(&forward_plan, kX, kY, z_size,
                                     CUFFT_D2Z),
                         "cufftPlan3d D2Z"))
            goto cleanup;
    } else if (!check_cufft(
                   cufftPlanMany(&forward_plan, 3, dimensions,
                                 forward_input_embed, 1, layout.volume,
                                 forward_output_embed, 1, layout.packed_volume,
                                 CUFFT_D2Z, batch_count),
                   "cufftPlanMany rank-3 D2Z")) {
        goto cleanup;
    }

    if (!check_cufft(cufftCreate(&inverse_plan), "create Z2D plan") ||
        !check_cufft(cufftSetAutoAllocation(inverse_plan, 0),
                     "disable Z2D auto allocation"))
        goto cleanup;
    size_t queried_size = 0;
    size_t make_size = 0;
    if (batch_count == 1) {
        if (!check_cufft(cufftGetSize3d(inverse_plan, kX, kY, z_size,
                                        CUFFT_Z2D, &queried_size),
                         "cufftGetSize3d Z2D") ||
            queried_size != layout.workspace_bytes ||
            !check_cufft(cufftMakePlan3d(inverse_plan, kX, kY, z_size,
                                         CUFFT_Z2D, &make_size),
                         "cufftMakePlan3d Z2D"))
            goto cleanup;
    } else {
        if (!check_cufft(cufftGetSizeMany(
                             inverse_plan, 3, dimensions,
                             inverse_input_embed, 1, layout.packed_volume,
                             inverse_output_embed, 1, layout.volume,
                             CUFFT_Z2D, batch_count, &queried_size),
                         "cufftGetSizeMany Z2D") ||
            queried_size != layout.workspace_bytes ||
            !check_cufft(cufftXtMakePlanMany(
                             inverse_plan, 3, wide_dimensions,
                             wide_inverse_input_embed, 1,
                             layout.packed_volume, CUDA_C_64F,
                             wide_inverse_output_embed, 1, layout.volume,
                             CUDA_R_64F, batch_count, &make_size,
                             CUDA_C_64F),
                         "cufftXtMakePlanMany Z2D"))
            goto cleanup;
    }
    if (make_size != layout.workspace_bytes) {
        fprintf(stderr, "FP64 rank-3 workspace %zu, expected %zu\n",
                make_size, layout.workspace_bytes);
        goto cleanup;
    }

    queried_size = 0;
    if (!check_cufft(cufftGetSizeMany(
                         inverse_plan, 3, dimensions,
                         forward_input_embed, 1, layout.volume,
                         forward_output_embed, 1, layout.packed_volume,
                         CUFFT_D2Z, batch_count, &queried_size),
                     "cufftGetSizeMany D2Z on configured Z2D plan") ||
        queried_size != layout.workspace_bytes ||
        !check_cufft(cufftSetWorkArea(inverse_plan, device_workspace),
                     "bind caller-owned FP64 workspace"))
        goto cleanup;

    if (!check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                    "create cuFFT stream") ||
        !check_cufft(cufftSetStream(forward_plan, stream),
                     "set D2Z stream") ||
        !check_cufft(cufftSetStream(inverse_plan, stream),
                     "set Z2D stream") ||
        !check_cuda(cudaStreamBeginCapture(stream,
                                          cudaStreamCaptureModeThreadLocal),
                    "begin D2Z graph capture"))
        goto cleanup;
    cufftResult status = batch_count == 1
        ? cufftExecD2Z(forward_plan, device_real + kGuard,
                       device_packed + kGuard)
        : cufftXtExec(forward_plan, device_real + kGuard,
                      device_packed + kGuard, CUFFT_FORWARD);
    if (!check_cufft(status, "rank-3 D2Z forward") ||
        !check_cuda(cudaStreamEndCapture(stream, &forward_graph),
                    "end D2Z graph capture") ||
        !check_cuda(cudaGraphInstantiate(&forward_executable, forward_graph,
                                         0),
                    "instantiate D2Z graph") ||
        !check_cuda(cudaGraphLaunch(forward_executable, stream),
                    "replay D2Z graph") ||
        !check_cuda(cudaGraphLaunch(forward_executable, stream),
                    "replay D2Z graph twice") ||
        !check_cuda(cudaStreamSynchronize(stream),
                    "synchronize D2Z graph") ||
        !check_cuda(cudaMemcpy(host_packed, device_packed,
                               packed_span * sizeof(*device_packed),
                               cudaMemcpyDeviceToHost),
                    "copy packed FP64 spectrum") ||
        !compare_packed(host_packed + kGuard, host_reference,
                        layout.packed_count))
        goto cleanup;
    if (host_packed[0].x != kSentinel ||
        host_packed[packed_span - 1].x != kSentinel ||
        host_real[0] != kSentinel || host_real[real_span - 1] != kSentinel) {
        fputs("rank-3 D2Z changed an input or output guard\n", stderr);
        goto cleanup;
    }

    if (!check_cuda(cudaStreamBeginCapture(stream,
                                          cudaStreamCaptureModeThreadLocal),
                    "begin Z2D graph capture"))
        goto cleanup;
    status = batch_count == 1
        ? cufftExecZ2D(inverse_plan, device_packed + kGuard,
                       device_inverse + kGuard)
        : cufftXtExec(inverse_plan, device_packed + kGuard,
                      device_inverse + kGuard, CUFFT_INVERSE);
    if (!check_cufft(status, "rank-3 Z2D inverse") ||
        !check_cuda(cudaStreamEndCapture(stream, &inverse_graph),
                    "end Z2D graph capture") ||
        !check_cuda(cudaGraphInstantiate(&inverse_executable, inverse_graph,
                                         0),
                    "instantiate Z2D graph") ||
        !check_cuda(cudaGraphLaunch(inverse_executable, stream),
                    "replay Z2D graph") ||
        !check_cuda(cudaGraphLaunch(inverse_executable, stream),
                    "replay Z2D graph twice") ||
        !check_cuda(cudaStreamSynchronize(stream),
                    "synchronize Z2D graph") ||
        !check_cuda(cudaMemcpy(host_inverse, device_inverse,
                               real_span * sizeof(*device_inverse),
                               cudaMemcpyDeviceToHost),
                    "copy Z2D output") ||
        !check_cuda(cudaMemcpy(host_real, device_real,
                               real_span * sizeof(*device_real),
                               cudaMemcpyDeviceToHost),
                    "check D2Z input preservation") ||
        !check_cuda(cudaMemcpy(host_packed, device_packed,
                               packed_span * sizeof(*device_packed),
                               cudaMemcpyDeviceToHost),
                    "check Z2D packed-input preservation") ||
        !check_cuda(cudaMemcpy(host_workspace, device_workspace,
                               workspace_span, cudaMemcpyDeviceToHost),
                    "copy FP64 workspace guard"))
        goto cleanup;

    if (host_real[0] != kSentinel ||
        host_real[real_span - 1] != kSentinel ||
        host_packed[0].x != kSentinel ||
        host_packed[packed_span - 1].x != kSentinel ||
        !compare_packed(host_packed + kGuard, host_reference,
                        layout.packed_count)) {
        fputs("rank-3 Z2D changed its input or a D2Z guard\n", stderr);
        goto cleanup;
    }
    for (int batch = 0; batch < batch_count; ++batch)
        for (int x = 0; x < kX; ++x)
            for (int y = 0; y < kY; ++y)
                for (int z = 0; z < z_size; ++z) {
                    const size_t index = full_index(
                        &layout, batch, x, y, z);
                    if (host_real[kGuard + index] !=
                        sample_value(batch, x, y, z)) {
                        fputs("rank-3 D2Z changed its real input\n", stderr);
                        goto cleanup;
                    }
                }

    for (size_t index = 0; index < layout.full_count; ++index) {
        const double expected = host_real[kGuard + index] *
                                (double)layout.volume;
        if (fabs(host_inverse[kGuard + index] - expected) > 1.0e-8) {
            fprintf(stderr,
                    "rank-3 Z2D mismatch z=%d at %zu: %.17g expected %.17g\n",
                    z_size, index, host_inverse[kGuard + index], expected);
            goto cleanup;
        }
    }
    if (host_inverse[0] != kSentinel ||
        host_inverse[real_span - 1] != kSentinel) {
        fputs("rank-3 Z2D changed an output guard\n", stderr);
        goto cleanup;
    }
    for (size_t index = layout.workspace_bytes; index < workspace_span; ++index)
        if (host_workspace[index] != kWorkspaceSentinel) {
            fprintf(stderr, "FP64 workspace overran guard byte %zu\n", index);
            goto cleanup;
        }
    printf("PASS FP64 rank-3 D2Z/Z2D z=%d batch=%d, packed DFT, caller workspace, "
           "and CUDA Graph replay\n", z_size, batch_count);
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
    return run_case(5, 1) && run_case(4, 2) ? 0 : 1;
}
