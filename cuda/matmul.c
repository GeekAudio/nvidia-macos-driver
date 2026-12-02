#include "cuda_subset.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check(CUresult result, const char *operation)
{
    if (result == CUDA_SUCCESS)
        return 1;

    const char *name = NULL;
    cuGetErrorName(result, &name);
    fprintf(stderr, "%s failed: %s (%d)\n", operation, name ? name : "unknown", result);
    return 0;
}

#define TRY(call) do { if (!check((call), #call)) goto done; } while (0)

static float matrix_value(unsigned int index, unsigned int modulus, int center, float scale)
{
    return ((int)(index % modulus) - center) * scale;
}

int main(int argc, char **argv)
{
    enum { rows = 19, columns = 21, inner = 13, block = 16 };
    const float alpha = 1.25f;
    const float beta = -0.5f;
    const size_t a_bytes = rows * inner * sizeof(float);
    const size_t b_bytes = inner * columns * sizeof(float);
    const size_t c_bytes = rows * columns * sizeof(float);
    float a[rows * inner];
    float b[inner * columns];
    float initial_c[rows * columns];
    float output[rows * columns];
    CUdevice device;
    CUcontext context = NULL;
    CUmodule module = NULL;
    CUfunction gemm = NULL;
    CUdeviceptr device_a = 0;
    CUdeviceptr device_b = 0;
    CUdeviceptr device_c = 0;
    char device_name[256];
    int status = EXIT_FAILURE;
    int transpose_a;
    int transpose_b;

    if (argc != 2) {
        fprintf(stderr, "usage: %s <macuda gemm.sm_86.cubin>\n", argv[0]);
        return EXIT_FAILURE;
    }

    TRY(cuInit(0));
    TRY(cuDeviceGet(&device, 0));
    TRY(cuDeviceGetName(device_name, sizeof(device_name), device));
    printf("GPU: %s\n", device_name);
    fflush(stdout);

    TRY(cuCtxCreate_v2(&context, 0, device));
    TRY(cuModuleLoad(&module, argv[1]));
    TRY(cuModuleGetFunction(&gemm, module, "tinyblas_gemm_f32"));
    TRY(cuMemAlloc_v2(&device_a, a_bytes));
    TRY(cuMemAlloc_v2(&device_b, b_bytes));
    TRY(cuMemAlloc_v2(&device_c, c_bytes));

    for (unsigned int index = 0; index < rows * inner; ++index)
        a[index] = matrix_value(index, 19, 9, 0.125f);
    for (unsigned int index = 0; index < inner * columns; ++index)
        b[index] = matrix_value(index, 17, 8, 0.0625f);
    for (unsigned int index = 0; index < rows * columns; ++index)
        initial_c[index] = matrix_value(index, 13, 6, 0.25f);

    for (transpose_a = 0; transpose_a <= 1; ++transpose_a) {
        for (transpose_b = 0; transpose_b <= 1; ++transpose_b) {
            int lda = transpose_a ? inner : rows;
            int ldb = transpose_b ? columns : inner;
            int ldc = rows;
            const unsigned int grid_x = (rows + block - 1) / block;
            const unsigned int grid_y = (columns + block - 1) / block;

            memcpy(output, initial_c, c_bytes);
            TRY(cuMemcpyHtoD_v2(device_a, a, a_bytes));
            TRY(cuMemcpyHtoD_v2(device_b, b, b_bytes));
            TRY(cuMemcpyHtoD_v2(device_c, initial_c, c_bytes));

            int m = rows;
            int n = columns;
            int k = inner;
            float kernel_alpha = alpha;
            float kernel_beta = beta;
            int op_a = transpose_a;
            int op_b = transpose_b;
            int input_dtype = 0;
            int output_dtype = 0;
            void *parameters[] = {
                &device_a, &device_b, &device_c,
                &m, &n, &k, &lda, &ldb, &ldc,
                &kernel_alpha, &kernel_beta,
                &op_a, &op_b, &input_dtype, &output_dtype
            };

            TRY(cuLaunchKernel(gemm, grid_x, grid_y, 1, block, block, 1,
                               0, NULL, parameters, NULL));
            TRY(cuCtxSynchronize());
            TRY(cuMemcpyDtoH_v2(output, device_c, c_bytes));

            for (int col = 0; col < columns; ++col) {
                for (int row = 0; row < rows; ++row) {
                    float accumulator = 0.0f;
                    for (int element = 0; element < inner; ++element) {
                        const int a_index = transpose_a
                            ? element + row * lda
                            : row + element * lda;
                        const int b_index = transpose_b
                            ? col + element * ldb
                            : element + col * ldb;
                        accumulator += a[a_index] * b[b_index];
                    }
                    const int output_index = row + col * ldc;
                    const float expected = alpha * accumulator + beta * initial_c[output_index];
                    /* All factors are small binary fractions, so the reference is exact. */
                    if (output[output_index] != expected) {
                        fprintf(stderr,
                                "opA=%c opB=%c C[%d,%d] expected=%.8g got=%.8g\n",
                                transpose_a ? 'T' : 'N', transpose_b ? 'T' : 'N',
                                row, col, expected, output[output_index]);
                        goto done;
                    }
                }
            }

            printf("PASS tinyblas_gemm_f32 opA=%c opB=%c grid=%ux%u block=%ux%u, CPU reference matched\n",
                   transpose_a ? 'T' : 'N', transpose_b ? 'T' : 'N',
                   grid_x, grid_y, block, block);
            fflush(stdout);
        }
    }
    status = EXIT_SUCCESS;

done:
    if (device_c && !check(cuMemFree_v2(device_c), "free C")) status = EXIT_FAILURE;
    if (device_b && !check(cuMemFree_v2(device_b), "free B")) status = EXIT_FAILURE;
    if (device_a && !check(cuMemFree_v2(device_a), "free A")) status = EXIT_FAILURE;
    if (module && !check(cuModuleUnload(module), "unload cubin")) status = EXIT_FAILURE;
    if (context && !check(cuCtxDestroy_v2(context), "destroy CUDA context")) status = EXIT_FAILURE;
    return status;
}
