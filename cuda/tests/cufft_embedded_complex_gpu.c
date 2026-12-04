#include <cufft.h>
#include <cufftXt.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { BATCH = 2, GUARD = 1, WORK_GUARD = 64 };
static const double sentinel = -941.5;

#define CHECK(call, expected) do { \
    const int status = (int)(call); \
    if (status != (int)(expected)) { \
        fprintf(stderr, "%s returned %d, expected %d\n", #call, status, (int)(expected)); \
        goto cleanup; \
    } \
} while (0)

struct layout {
    int embed_y;
    int embed_z;
    int stride;
    int distance;
};

static size_t physical_index(
    struct layout layout, int batch, int x, int y, int z)
{
    return GUARD + ((size_t)batch * layout.distance) +
        (((size_t)x * layout.embed_y + y) * layout.embed_z + z) * layout.stride;
}

static double component(const void *buffer, size_t slot, bool fp64)
{
    return fp64 ? ((const double *)buffer)[slot] : ((const float *)buffer)[slot];
}

static void write_component(void *buffer, size_t slot, bool fp64, double value)
{
    if (fp64)
        ((double *)buffer)[slot] = value;
    else
        ((float *)buffer)[slot] = (float)value;
}

static bool check_dft(
    const void *input, const void *output, struct layout input_layout,
    struct layout output_layout, const int dimensions[3],
    bool fp64, int direction)
{
    const int nx = dimensions[0], ny = dimensions[1], nz = dimensions[2];
    const double tau = 6.283185307179586476925286766559;
    const double tolerance = fp64 ? 2.0e-11 : 5.0e-4;
    for (int batch = 0; batch < BATCH; ++batch) {
        for (int kx = 0; kx < nx; ++kx)
            for (int ky = 0; ky < ny; ++ky)
                for (int kz = 0; kz < nz; ++kz) {
                    double real = 0.0, imaginary = 0.0;
                    for (int x = 0; x < nx; ++x)
                        for (int y = 0; y < ny; ++y)
                            for (int z = 0; z < nz; ++z) {
                                const double angle = direction * tau *
                                    ((double)kx * x / nx + (double)ky * y / ny +
                                     (double)kz * z / nz);
                                const size_t sample = physical_index(
                                    input_layout, batch, x, y, z) * 2u;
                                const double a = component(input, sample, fp64);
                                const double b = component(input, sample + 1, fp64);
                                real += a * cos(angle) - b * sin(angle);
                                imaginary += a * sin(angle) + b * cos(angle);
                            }
                    const size_t sample = physical_index(
                        output_layout, batch, kx, ky, kz) * 2u;
                    if (!(fabs(component(output, sample, fp64) - real) <= tolerance) ||
                        !(fabs(component(output, sample + 1, fp64) - imaginary) <= tolerance)) {
                        fprintf(stderr, "embedded DFT mismatch at (%d,%d,%d,%d)\n",
                                batch, kx, ky, kz);
                        return false;
                    }
                }
    }
    return true;
}

static bool run_case(int rank, bool fp64, bool in_place, bool unit)
{
    const int nx = rank == 3 && !unit ? 2 : 1;
    const int ny = unit ? 1 : 3;
    const int nz = unit ? 1 : rank == 3 ? 5 : 4;
    const int direction = fp64 ? CUFFT_INVERSE : CUFFT_FORWARD;
    const int dimensions[] = {nx, ny, nz};
    const size_t scalar_bytes = fp64 ? sizeof(double) : sizeof(float);
    const size_t element_bytes = 2u * scalar_bytes;
    const size_t work_bytes = unit ? 0 : 3u * nx * ny * nz * BATCH * element_bytes;
    const struct layout input_layout = in_place
        ? (struct layout){ny + 1, nz + 2, 2, 1}
        : (struct layout){ny + 2, nz + 1, 3, 3 * nx * (ny + 2) * (nz + 1) + 5};
    const struct layout output_layout = in_place
        ? input_layout
        : (struct layout){ny + 1, nz + 3, 2, 1};
    const size_t input_count = physical_index(
        input_layout, BATCH - 1, nx - 1, ny - 1, nz - 1) + 1u + GUARD;
    const size_t output_count = physical_index(
        output_layout, BATCH - 1, nx - 1, ny - 1, nz - 1) + 1u + GUARD;
    long long n[] = {nx, ny, nz};
    long long input_embed[] = {nx, input_layout.embed_y, input_layout.embed_z};
    long long output_embed[] = {nx, output_layout.embed_y, output_layout.embed_z};

    void *initial = malloc(input_count * element_bytes);
    void *result = malloc(output_count * element_bytes);
    bool *written = calloc(output_count, sizeof(*written));
    unsigned char *workspace = malloc(work_bytes + WORK_GUARD);
    unsigned char *gpu_input = NULL, *gpu_output = NULL, *gpu_workspace = NULL;
    cufftHandle plan = 0;
    cudaStream_t stream = NULL;
    cudaGraph_t graph = NULL;
    cudaGraphExec_t executable = NULL;
    bool passed = false;
    if (!initial || !result || !written || !workspace)
        goto cleanup;
    for (int batch = 0; batch < BATCH; ++batch)
        for (int x = 0; x < nx; ++x)
            for (int y = 0; y < ny; ++y)
                for (int z = 0; z < nz; ++z)
                    written[physical_index(output_layout, batch, x, y, z)] = true;

    CHECK(cudaMalloc((void **)&gpu_input, input_count * element_bytes), cudaSuccess);
    if (in_place) {
        gpu_output = gpu_input;
    } else {
        CHECK(cudaMalloc((void **)&gpu_output, output_count * element_bytes), cudaSuccess);
    }
    CHECK(cudaMalloc((void **)&gpu_workspace, work_bytes + WORK_GUARD), cudaSuccess);
    memset(workspace, 0xcd, work_bytes + WORK_GUARD);
    CHECK(cudaMemcpy(gpu_workspace, workspace, work_bytes + WORK_GUARD,
                     cudaMemcpyHostToDevice), cudaSuccess);

    CHECK(cufftCreate(&plan), CUFFT_SUCCESS);
    CHECK(cufftSetAutoAllocation(plan, 0), CUFFT_SUCCESS);
    size_t work = 0;
    const int first_axis = 3 - rank;
    CHECK(cufftMakePlanMany64(plan, rank, n + first_axis, input_embed + first_axis,
                             input_layout.stride, input_layout.distance,
                             output_embed + first_axis, output_layout.stride,
                             output_layout.distance, fp64 ? CUFFT_Z2Z : CUFFT_C2C,
                             BATCH, &work), CUFFT_SUCCESS);
    if (work != work_bytes) {
        fprintf(stderr, "workspace %zu, expected %zu\n", work, work_bytes);
        goto cleanup;
    }
    CHECK(cufftSetWorkArea(plan, gpu_workspace), CUFFT_SUCCESS);
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    CHECK(cufftSetStream(plan, stream), CUFFT_SUCCESS);
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    CHECK(cufftXtExec(plan, gpu_input + GUARD * element_bytes,
                     gpu_output + GUARD * element_bytes, direction), CUFFT_SUCCESS);
    CHECK(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    CHECK(cudaGraphInstantiate(&executable, graph, 0), cudaSuccess);

    for (int replay = 0; replay < 2; ++replay) {
        for (size_t i = 0; i < input_count * 2u; ++i)
            write_component(initial, i, fp64, sentinel);
        for (int batch = 0; batch < BATCH; ++batch)
            for (int x = 0; x < nx; ++x)
                for (int y = 0; y < ny; ++y)
                    for (int z = 0; z < nz; ++z) {
                        const size_t index = physical_index(
                            input_layout, batch, x, y, z) * 2u;
                        const double phase = (3 * batch + 5 * x + 7 * y + z + 5 * replay) / 11.0;
                        write_component(initial, index, fp64, sin(phase));
                        write_component(initial, index + 1, fp64, cos(phase));
                    }
        CHECK(cudaMemcpy(gpu_input, initial, input_count * element_bytes,
                         cudaMemcpyHostToDevice), cudaSuccess);
        if (!in_place) {
            for (size_t i = 0; i < output_count * 2u; ++i)
                write_component(result, i, fp64, sentinel);
            CHECK(cudaMemcpy(gpu_output, result, output_count * element_bytes,
                             cudaMemcpyHostToDevice), cudaSuccess);
        }

        CHECK(cudaGraphLaunch(executable, stream), cudaSuccess);
        CHECK(cudaStreamSynchronize(stream), cudaSuccess);
        CHECK(cudaMemcpy(result, gpu_output, output_count * element_bytes,
                         cudaMemcpyDeviceToHost), cudaSuccess);
        if (!check_dft(initial, result, input_layout, output_layout,
                       dimensions, fp64, direction))
            goto cleanup;
        for (size_t i = 0; i < output_count; ++i)
            if (!written[i] && (component(result, i * 2u, fp64) != sentinel ||
                                component(result, i * 2u + 1u, fp64) != sentinel)) {
                fprintf(stderr, "embedded output overwrote hole or guard at %zu\n", i);
                goto cleanup;
            }
    }
    CHECK(cudaMemcpy(workspace, gpu_workspace, work_bytes + WORK_GUARD,
                     cudaMemcpyDeviceToHost), cudaSuccess);
    for (size_t i = work_bytes; i < work_bytes + WORK_GUARD; ++i)
        if (workspace[i] != 0xcd)
            goto cleanup;
    printf("PASS embedded rank-%d FP%d complex %s%s, CPU DFT, interleaved batches, guards and replay\n",
           rank, fp64 ? 64 : 32, in_place ? "in-place" : "out-of-place",
           unit ? " unit transform" : "");
    passed = true;

cleanup:
    if (executable)
        (void)cudaGraphExecDestroy(executable);
    if (graph)
        (void)cudaGraphDestroy(graph);
    if (plan)
        (void)cufftDestroy(plan);
    if (stream)
        (void)cudaStreamDestroy(stream);
    if (gpu_output && gpu_output != gpu_input)
        (void)cudaFree(gpu_output);
    if (gpu_input)
        (void)cudaFree(gpu_input);
    if (gpu_workspace)
        (void)cudaFree(gpu_workspace);
    free(initial);
    free(result);
    free(written);
    free(workspace);
    return passed;
}

int main(void)
{
    return run_case(2, false, false, false) && run_case(3, false, true, false) &&
           run_case(2, true, true, false) && run_case(3, true, false, false) &&
           run_case(3, true, false, true)
        ? EXIT_SUCCESS : EXIT_FAILURE;
}
