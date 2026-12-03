#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { GUARD_VALUES = 16 };

struct fft_case {
    const char *name;
    int batches;
    int input_channels;
    int output_channels;
    int height;
    int width;
    int filter_height;
    int filter_width;
    int pad_h;
    int pad_w;
    int stride_h;
    int stride_w;
    int dilation_h;
    int dilation_w;
    int groups;
    cudnnTensorFormat_t format;
    cudnnConvolutionMode_t mode;
    float alpha;
    float beta;
};

static int check_cuda(cudaError_t status, const char *call)
{
    if (status == cudaSuccess)
        return 1;
    fprintf(stderr, "%s: CUDA %d (%s)\n", call, (int)status,
            cudaGetErrorString(status));
    return 0;
}

static int check_cudnn(cudnnStatus_t status, const char *call)
{
    if (status == CUDNN_STATUS_SUCCESS)
        return 1;
    fprintf(stderr, "%s: cuDNN %d (%s)\n", call, (int)status,
            cudnnGetErrorString(status));
    return 0;
}

#define CUDA_TRY(call) do { if (!check_cuda((call), #call)) goto cleanup; } while (0)
#define DNN_TRY(call) do { if (!check_cudnn((call), #call)) goto cleanup; } while (0)

static void fill_values(float *values, size_t count, uint32_t seed)
{
    for (size_t index = 0; index < count; ++index) {
        seed = seed * 1664525u + 1013904223u;
        values[index] = (float)((int)((seed >> 9) % 401u) - 200) / 512.0f;
    }
}

static int compare_gradients(const char *name, const float *expected,
                             const float *actual, const float *prior,
                             size_t gradient_count)
{
    float max_error = 0.0f;
    for (size_t index = 0; index < gradient_count; ++index) {
        float error = fabsf(actual[index] - expected[index]);
        float tolerance = 3.0e-4f * fmaxf(1.0f, fabsf(expected[index]));
        if (!isfinite(error) || error > tolerance) {
            fprintf(stderr, "%s gradient %zu: direct %.9g FFT %.9g, error %.9g\n",
                    name, index, expected[index], actual[index], error);
            return 0;
        }
        max_error = fmaxf(max_error, error);
    }
    if (memcmp(actual + gradient_count, prior + gradient_count,
               GUARD_VALUES * sizeof(*prior)) ||
        memcmp(expected + gradient_count, prior + gradient_count,
               GUARD_VALUES * sizeof(*prior))) {
        fprintf(stderr, "%s: writes changed the trailing gradient guard\n", name);
        return 0;
    }
    printf("PASS cuDNN FFT_TILING %s: %zu gradients, max abs %.9g\n",
           name, gradient_count, max_error);
    return 1;
}

static int run_case(cudnnHandle_t handle, cudaStream_t stream,
                    const struct fft_case *test)
{
    cudnnFilterDescriptor_t filter = NULL;
    cudnnTensorDescriptor_t diff = NULL;
    cudnnTensorDescriptor_t gradient = NULL;
    cudnnConvolutionDescriptor_t convolution = NULL;
    void *device_filter = NULL;
    void *device_diff = NULL;
    void *device_direct = NULL;
    void *device_fft = NULL;
    void *direct_workspace = NULL;
    void *fft_workspace = NULL;
    float *host_filter = NULL;
    float *host_diff = NULL;
    float *host_prior = NULL;
    float *host_direct = NULL;
    float *host_fft = NULL;
    int passed = 0;
    int diff_n, diff_c, diff_h, diff_w;
    size_t direct_bytes = 0;
    size_t fft_bytes = 0;

    DNN_TRY(cudnnCreateTensorDescriptor(&gradient));
    DNN_TRY(cudnnCreateTensorDescriptor(&diff));
    DNN_TRY(cudnnCreateFilterDescriptor(&filter));
    DNN_TRY(cudnnCreateConvolutionDescriptor(&convolution));
    DNN_TRY(cudnnSetTensor4dDescriptor(gradient, test->format, CUDNN_DATA_FLOAT,
                                       test->batches, test->input_channels,
                                       test->height, test->width));
    DNN_TRY(cudnnSetFilter4dDescriptor(filter, CUDNN_DATA_FLOAT, test->format,
                                       test->output_channels,
                                       test->input_channels / test->groups,
                                       test->filter_height, test->filter_width));
    DNN_TRY(cudnnSetConvolution2dDescriptor(
        convolution, test->pad_h, test->pad_w, test->stride_h, test->stride_w,
        test->dilation_h, test->dilation_w, test->mode, CUDNN_DATA_FLOAT));
    DNN_TRY(cudnnSetConvolutionGroupCount(convolution, test->groups));
    DNN_TRY(cudnnGetConvolution2dForwardOutputDim(convolution, gradient, filter,
                                                 &diff_n, &diff_c, &diff_h, &diff_w));
    DNN_TRY(cudnnSetTensor4dDescriptor(diff, test->format, CUDNN_DATA_FLOAT,
                                       diff_n, diff_c, diff_h, diff_w));
    DNN_TRY(cudnnGetConvolutionBackwardDataWorkspaceSize(
        handle, filter, diff, convolution, gradient,
        CUDNN_CONVOLUTION_BWD_DATA_ALGO_1, &direct_bytes));
    DNN_TRY(cudnnGetConvolutionBackwardDataWorkspaceSize(
        handle, filter, diff, convolution, gradient,
        CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING, &fft_bytes));
    if (fft_bytes == 0) {
        fprintf(stderr, "%s: FFT_TILING did not request an FFT work area\n",
                test->name);
        goto cleanup;
    }

    const size_t filter_count =
        (size_t)test->output_channels * (test->input_channels / test->groups) *
        test->filter_height * test->filter_width;
    const size_t diff_count = (size_t)diff_n * diff_c * diff_h * diff_w;
    const size_t gradient_count =
        (size_t)test->batches * test->input_channels * test->height * test->width;
    const size_t guarded_count = gradient_count + GUARD_VALUES;
    const size_t guarded_bytes = guarded_count * sizeof(float);
    host_filter = malloc(filter_count * sizeof(*host_filter));
    host_diff = malloc(diff_count * sizeof(*host_diff));
    host_prior = malloc(guarded_bytes);
    host_direct = malloc(guarded_bytes);
    host_fft = malloc(guarded_bytes);
    if (!host_filter || !host_diff || !host_prior || !host_direct || !host_fft) {
        fprintf(stderr, "%s: host allocation failed\n", test->name);
        goto cleanup;
    }
    fill_values(host_filter, filter_count, 15);
    fill_values(host_diff, diff_count, 81);
    fill_values(host_prior, guarded_count, 207);
    if (test->beta == 0.0f) {
        for (size_t index = 0; index < gradient_count; ++index)
            host_prior[index] = NAN;
    }

    CUDA_TRY(cudaMalloc(&device_filter, filter_count * sizeof(float)));
    CUDA_TRY(cudaMalloc(&device_diff, diff_count * sizeof(float)));
    CUDA_TRY(cudaMalloc(&device_direct, guarded_bytes));
    CUDA_TRY(cudaMalloc(&device_fft, guarded_bytes));
    if (direct_bytes)
        CUDA_TRY(cudaMalloc(&direct_workspace, direct_bytes));
    CUDA_TRY(cudaMalloc(&fft_workspace, fft_bytes));
    CUDA_TRY(cudaMemcpy(device_filter, host_filter,
                        filter_count * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_diff, host_diff, diff_count * sizeof(float),
                        cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_direct, host_prior, guarded_bytes, cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(device_fft, host_prior, guarded_bytes, cudaMemcpyHostToDevice));

    DNN_TRY(cudnnConvolutionBackwardData(
        handle, &test->alpha, filter, device_filter, diff, device_diff,
        convolution, CUDNN_CONVOLUTION_BWD_DATA_ALGO_1, direct_workspace,
        direct_bytes, &test->beta, gradient, device_direct));
    DNN_TRY(cudnnConvolutionBackwardData(
        handle, &test->alpha, filter, device_filter, diff, device_diff,
        convolution, CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING, fft_workspace,
        fft_bytes, &test->beta, gradient, device_fft));
    CUDA_TRY(cudaStreamSynchronize(stream));
    CUDA_TRY(cudaMemcpy(host_direct, device_direct, guarded_bytes, cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(host_fft, device_fft, guarded_bytes, cudaMemcpyDeviceToHost));
    passed = compare_gradients(test->name, host_direct, host_fft, host_prior,
                               gradient_count);

cleanup:
    if (fft_workspace)
        (void)cudaFree(fft_workspace);
    if (direct_workspace)
        (void)cudaFree(direct_workspace);
    if (device_fft)
        (void)cudaFree(device_fft);
    if (device_direct)
        (void)cudaFree(device_direct);
    if (device_diff)
        (void)cudaFree(device_diff);
    if (device_filter)
        (void)cudaFree(device_filter);
    free(host_fft);
    free(host_direct);
    free(host_prior);
    free(host_diff);
    free(host_filter);
    if (convolution)
        (void)cudnnDestroyConvolutionDescriptor(convolution);
    if (filter)
        (void)cudnnDestroyFilterDescriptor(filter);
    if (diff)
        (void)cudnnDestroyTensorDescriptor(diff);
    if (gradient)
        (void)cudnnDestroyTensorDescriptor(gradient);
    return passed;
}

int main(void)
{
    static const struct fft_case cases[] = {
        {
            .name = "overlapping NCHW tiles with beta",
            .batches = 1, .input_channels = 2, .output_channels = 3,
            .height = 37, .width = 39, .filter_height = 3, .filter_width = 4,
            .pad_h = 1, .pad_w = 2, .stride_h = 1, .stride_w = 1,
            .dilation_h = 1, .dilation_w = 1, .groups = 1,
            .format = CUDNN_TENSOR_NCHW, .mode = CUDNN_CROSS_CORRELATION,
            .alpha = 0.75f, .beta = -0.25f,
        },
        {
            .name = "grouped NHWC with nonuniform stride and dilation",
            .batches = 2, .input_channels = 4, .output_channels = 4,
            .height = 36, .width = 42, .filter_height = 3, .filter_width = 2,
            .pad_h = 2, .pad_w = 1, .stride_h = 2, .stride_w = 1,
            .dilation_h = 2, .dilation_w = 3, .groups = 2,
            .format = CUDNN_TENSOR_NHWC, .mode = CUDNN_CROSS_CORRELATION,
            .alpha = 1.0f, .beta = 0.0f,
        },
        {
            .name = "convolution filter reversal",
            .batches = 1, .input_channels = 2, .output_channels = 2,
            .height = 33, .width = 34, .filter_height = 2, .filter_width = 3,
            .pad_h = 1, .pad_w = 2, .stride_h = 1, .stride_w = 2,
            .dilation_h = 1, .dilation_w = 2, .groups = 1,
            .format = CUDNN_TENSOR_NCHW, .mode = CUDNN_CONVOLUTION,
            .alpha = -0.5f, .beta = 0.5f,
        },
    };
    cudnnHandle_t handle = NULL;
    cudaStream_t stream = NULL;
    int result = 1;

    CUDA_TRY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    DNN_TRY(cudnnCreate(&handle));
    DNN_TRY(cudnnSetStream(handle, stream));
    for (size_t index = 0; index < sizeof(cases) / sizeof(cases[0]); ++index) {
        if (!run_case(handle, stream, &cases[index]))
            goto cleanup;
    }
    result = 0;

cleanup:
    if (handle)
        (void)cudnnDestroy(handle);
    if (stream)
        (void)cudaStreamDestroy(stream);
    return result;
}
