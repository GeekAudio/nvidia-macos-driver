#include <cufft.h>
#include <cufftXt.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { NX = 2, NY = 3, GUARD = 2, WORK_GUARD = 64 };
static const double sentinel = -317.25;

#define CHECK(call, expected) do { \
    const int status = (int)(call); \
    if (status != (int)(expected)) { \
        fprintf(stderr, "%s returned %d, expected %d\n", #call, status, (int)(expected)); \
        goto cleanup; \
    } \
} while (0)

static double load_real(const void *buffer, size_t index, bool fp64)
{
    return fp64 ? ((const double *)buffer)[index] : ((const float *)buffer)[index];
}

static void store_real(void *buffer, size_t index, bool fp64, double value)
{
    if (fp64)
        ((double *)buffer)[index] = value;
    else
        ((float *)buffer)[index] = (float)value;
}

static bool check_spectrum(const void *initial, const void *spectrum,
                           int depth, int padded_depth, int batch, bool fp64)
{
    const double tau = 6.283185307179586476925286766559;
    const double tolerance = fp64 ? 2.0e-11 : 5.0e-4;
    const size_t batch_base = GUARD + (size_t)batch * NX * NY * padded_depth;
    for (int kx = 0; kx < NX; ++kx) {
        for (int ky = 0; ky < NY; ++ky) {
            for (int kz = 0; kz <= depth / 2; ++kz) {
                double real = 0.0;
                double imaginary = 0.0;
                for (int x = 0; x < NX; ++x)
                    for (int y = 0; y < NY; ++y)
                        for (int z = 0; z < depth; ++z) {
                            const double angle = -tau * ((double)kx * x / NX +
                                (double)ky * y / NY + (double)kz * z / depth);
                            const size_t index = batch_base +
                                (size_t)(x * NY + y) * padded_depth + z;
                            const double value = load_real(initial, index, fp64);
                            real += value * cos(angle);
                            imaginary += value * sin(angle);
                        }
                const size_t bin = batch_base +
                    (size_t)(kx * NY + ky) * padded_depth + 2 * kz;
                if (!(fabs(load_real(spectrum, bin, fp64) - real) <= tolerance) ||
                    !(fabs(load_real(spectrum, bin + 1, fp64) - imaginary) <= tolerance)) {
                    fprintf(stderr, "packed DFT mismatch at batch %d, bin (%d,%d,%d)\n",
                            batch, kx, ky, kz);
                    return false;
                }
            }
        }
    }
    return true;
}

static bool guards_match(const void *buffer, size_t count, bool fp64)
{
    for (size_t i = 0; i < GUARD; ++i)
        if (load_real(buffer, i, fp64) != sentinel ||
            load_real(buffer, count - 1u - i, fp64) != sentinel)
            return false;
    return true;
}

static bool run_case(int depth, int batch_count, bool fp64, bool in_place)
{
    const size_t scalar_bytes = fp64 ? sizeof(double) : sizeof(float);
    const int packed_depth = depth / 2 + 1;
    const int padded_depth = 2 * packed_depth;
    const int rows = NX * NY * batch_count;
    const size_t real_count = GUARD * 2u + (size_t)rows * padded_depth;
    const size_t bytes = real_count * scalar_bytes;
    const size_t workspace_bytes = (size_t)rows * depth * 7u * scalar_bytes;
    const size_t workspace_span = workspace_bytes + WORK_GUARD;
    const cufftType forward_type = fp64 ? CUFFT_D2Z : CUFFT_R2C;
    const cufftType inverse_type = fp64 ? CUFFT_Z2D : CUFFT_C2R;
    long long dimensions[] = {NX, NY, depth};
    long long real_embed[] = {NX, NY, padded_depth};
    long long packed_embed[] = {NX, NY, packed_depth};
    cufftHandle forward = 0, inverse = 0;
    cudaStream_t stream = NULL;
    cudaGraph_t forward_graph = NULL, inverse_graph = NULL;
    cudaGraphExec_t forward_exec = NULL, inverse_exec = NULL;
    unsigned char *device_real = NULL, *device_spectrum = NULL;
    unsigned char *device_workspace = NULL;
    void *initial = malloc(bytes);
    void *spectrum = malloc(bytes);
    void *output = malloc(bytes);
    unsigned char *workspace = malloc(workspace_span);
    bool passed = false;
    if (!initial || !spectrum || !output || !workspace)
        goto cleanup;

    for (size_t i = 0; i < real_count; ++i) {
        store_real(initial, i, fp64, sentinel);
        store_real(spectrum, i, fp64, sentinel);
    }
    for (int row = 0; row < rows; ++row)
        for (int z = 0; z < depth; ++z)
            store_real(initial, GUARD + (size_t)row * padded_depth + z, fp64,
                       sin(0.4 * row + 0.7 * z) + (double)(3 * row + z) / 8.0);
    memset(workspace, 0xa7, workspace_span);
    CHECK(cudaMalloc((void **)&device_real, bytes), cudaSuccess);
    if (in_place) {
        device_spectrum = device_real;
    } else {
        CHECK(cudaMalloc((void **)&device_spectrum, bytes), cudaSuccess);
        CHECK(cudaMemcpy(device_spectrum, spectrum, bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    }
    CHECK(cudaMalloc((void **)&device_workspace, workspace_span), cudaSuccess);
    CHECK(cudaMemcpy(device_workspace, workspace, workspace_span, cudaMemcpyHostToDevice),
          cudaSuccess);
    CHECK(cudaMemcpy(device_real, initial, bytes, cudaMemcpyHostToDevice), cudaSuccess);
    void *real = device_real + GUARD * scalar_bytes;
    void *packed = device_spectrum + GUARD * scalar_bytes;

    CHECK(cufftCreate(&inverse), CUFFT_SUCCESS);
    CHECK(cufftSetAutoAllocation(inverse, 0), CUFFT_SUCCESS);
    size_t work = 0;
    if (batch_count == 1) {
        CHECK(cufftPlan3d(&forward, NX, NY, depth, forward_type), CUFFT_SUCCESS);
        CHECK(cufftMakePlan3d(inverse, NX, NY, depth, inverse_type, &work), CUFFT_SUCCESS);
    } else {
        CHECK(cufftCreate(&forward), CUFFT_SUCCESS);
        CHECK(cufftMakePlanMany64(forward, 3, dimensions, real_embed, 1,
                                 NX * NY * padded_depth, packed_embed, 1,
                                 NX * NY * packed_depth, forward_type, batch_count,
                                 &work), CUFFT_SUCCESS);
        CHECK(cufftMakePlanMany64(inverse, 3, dimensions, packed_embed, 1,
                                 NX * NY * packed_depth, real_embed, 1,
                                 NX * NY * padded_depth, inverse_type, batch_count,
                                 &work), CUFFT_SUCCESS);
    }
    if (work != workspace_bytes) {
        fprintf(stderr, "workspace size %zu, expected %zu\n", work, workspace_bytes);
        goto cleanup;
    }
    CHECK(cufftSetWorkArea(inverse, device_workspace), CUFFT_SUCCESS);
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    CHECK(cufftSetStream(forward, stream), CUFFT_SUCCESS);
    CHECK(cufftSetStream(inverse, stream), CUFFT_SUCCESS);

    if (in_place) {
        void *misaligned = device_real + scalar_bytes;
        void *undersized = device_real + 6u * scalar_bytes;
        CHECK(cufftXtExec(forward, misaligned, misaligned, CUFFT_FORWARD),
              CUFFT_INVALID_VALUE);
        CHECK(cufftXtExec(forward, undersized, undersized, CUFFT_FORWARD),
              CUFFT_INVALID_VALUE);
    }

    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    CHECK(cufftXtExec(forward, real, packed, CUFFT_FORWARD), CUFFT_SUCCESS);
    CHECK(cudaStreamEndCapture(stream, &forward_graph), cudaSuccess);
    CHECK(cudaGraphInstantiate(&forward_exec, forward_graph, 0), cudaSuccess);
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    CHECK(cufftXtExec(inverse, packed, real, CUFFT_INVERSE), CUFFT_SUCCESS);
    CHECK(cudaStreamEndCapture(stream, &inverse_graph), cudaSuccess);
    CHECK(cudaGraphInstantiate(&inverse_exec, inverse_graph, 0), cudaSuccess);

    for (int replay = 0; replay < 2; ++replay) {
        CHECK(cudaMemcpy(device_real, initial, bytes, cudaMemcpyHostToDevice), cudaSuccess);
        CHECK(cudaGraphLaunch(forward_exec, stream), cudaSuccess);
        CHECK(cudaStreamSynchronize(stream), cudaSuccess);
        CHECK(cudaMemcpy(spectrum, device_spectrum, bytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
        if (!guards_match(spectrum, real_count, fp64))
            goto cleanup;
        for (int batch = 0; batch < batch_count; ++batch)
            if (!check_spectrum(initial, spectrum, depth, padded_depth, batch, fp64))
                goto cleanup;

        CHECK(cudaGraphLaunch(inverse_exec, stream), cudaSuccess);
        CHECK(cudaStreamSynchronize(stream), cudaSuccess);
        CHECK(cudaMemcpy(output, device_real, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        if (!guards_match(output, real_count, fp64))
            goto cleanup;
        const double tolerance = fp64 ? 2.0e-11 : 1.0e-3;
        for (int row = 0; row < rows; ++row) {
            for (int z = 0; z < padded_depth; ++z) {
                const size_t index = GUARD + (size_t)row * padded_depth + z;
                const double expected = z < depth
                    ? load_real(initial, index, fp64) * NX * NY * depth
                    : load_real(in_place ? spectrum : initial, index, fp64);
                if (!(fabs(load_real(output, index, fp64) - expected) <= tolerance)) {
                    fprintf(stderr, "inverse/padding mismatch at row %d, z=%d\n", row, z);
                    goto cleanup;
                }
            }
        }
    }
    CHECK(cudaMemcpy(workspace, device_workspace, workspace_span, cudaMemcpyDeviceToHost),
          cudaSuccess);
    for (size_t i = workspace_bytes; i < workspace_span; ++i)
        if (workspace[i] != 0xa7)
            goto cleanup;

    printf("PASS rank-3 padded FP%d %s depth=%d batch=%d, CPU DFT, guarded workspace and repeated graph replay\n",
           fp64 ? 64 : 32, in_place ? "in-place" : "out-of-place",
           depth, batch_count);
    passed = true;

cleanup:
    if (forward_exec) (void)cudaGraphExecDestroy(forward_exec);
    if (inverse_exec) (void)cudaGraphExecDestroy(inverse_exec);
    if (forward_graph) (void)cudaGraphDestroy(forward_graph);
    if (inverse_graph) (void)cudaGraphDestroy(inverse_graph);
    if (forward) (void)cufftDestroy(forward);
    if (inverse) (void)cufftDestroy(inverse);
    if (stream) (void)cudaStreamDestroy(stream);
    if (device_spectrum && device_spectrum != device_real) (void)cudaFree(device_spectrum);
    if (device_real) (void)cudaFree(device_real);
    if (device_workspace) (void)cudaFree(device_workspace);
    free(initial);
    free(spectrum);
    free(output);
    free(workspace);
    return passed;
}

int main(void)
{
    for (int precision = 0; precision < 2; ++precision) {
        const bool fp64 = precision != 0;
        if (!run_case(5, 1, fp64, true) || !run_case(4, 2, fp64, true) ||
            !run_case(5, 2, fp64, false))
            return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
