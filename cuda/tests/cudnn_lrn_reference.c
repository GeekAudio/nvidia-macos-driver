#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef NVK_CUDNN_LRN_GPU_TEST
#include <cuda_runtime_api.h>
#include <cudnn.h>
#endif

enum { LRN_RANK = 4, LRN_GUARD_EXTRA = 7 };
static const float kGuard = -9187.375f;

struct lrn_ref_case {
  uint32_t dimensions[LRN_RANK];
  uint32_t strides[4][LRN_RANK]; /* x, y, dy, dx */
  uint32_t window;
  float lrn_alpha;
  float lrn_beta;
  float lrn_k;
};

static uint64_t tensor_offset(const uint32_t strides[LRN_RANK], uint32_t n,
                              uint32_t c, uint32_t h, uint32_t w) {
  return (uint64_t)n * strides[0] + (uint64_t)c * strides[1] +
         (uint64_t)h * strides[2] + (uint64_t)w * strides[3];
}

static size_t tensor_span(const struct lrn_ref_case *test, unsigned role) {
  uint64_t span = 1;
  for (unsigned axis = 0; axis < LRN_RANK; ++axis)
    span += (uint64_t)(test->dimensions[axis] - 1u) *
            test->strides[role][axis];
  return (size_t)span;
}

static float normalization_scale(const struct lrn_ref_case *test,
                                 const float *x, uint32_t n, uint32_t channel,
                                 uint32_t h, uint32_t w) {
  const uint32_t channels = test->dimensions[1];
  const uint32_t left = (test->window - 1u) / 2u;
  const uint32_t right = test->window - left - 1u;
  const uint32_t first = channel > left ? channel - left : 0u;
  const uint32_t last = channel + right < channels ? channel + right : channels - 1u;
  float sum = 0.0f;
  for (uint32_t ch = first; ch <= last; ++ch) {
    const float value = x[tensor_offset(test->strides[0], n, ch, h, w)];
    sum += value * value;
  }
  return test->lrn_k + (test->lrn_alpha / (float)test->window) * sum;
}

static void lrn_forward_reference(const struct lrn_ref_case *test,
                                 const float *x, float *y, float alpha,
                                 float beta) {
  const uint32_t batches = test->dimensions[0];
  const uint32_t channels = test->dimensions[1];
  const uint32_t height = test->dimensions[2];
  const uint32_t width = test->dimensions[3];
  for (uint32_t n = 0; n < batches; ++n)
    for (uint32_t c = 0; c < channels; ++c)
      for (uint32_t h = 0; h < height; ++h)
        for (uint32_t w = 0; w < width; ++w) {
          const uint64_t x_index = tensor_offset(test->strides[0], n, c, h, w);
          const uint64_t y_index = tensor_offset(test->strides[1], n, c, h, w);
          const float scale = normalization_scale(test, x, n, c, h, w);
          const float normalized = x[x_index] * powf(scale, -test->lrn_beta);
          const float old_y = beta == 0.0f ? 0.0f : beta * y[y_index];
          y[y_index] = alpha * normalized + old_y;
        }
}

static void lrn_backward_reference(const struct lrn_ref_case *test,
                                  const float *y, const float *dy,
                                  const float *x, float *dx, float alpha,
                                  float beta) {
  (void)y; /* The analytic derivative is recomputed from x and the descriptor. */
  const uint32_t batches = test->dimensions[0];
  const uint32_t channels = test->dimensions[1];
  const uint32_t height = test->dimensions[2];
  const uint32_t width = test->dimensions[3];
  const uint32_t left = (test->window - 1u) / 2u;
  const uint32_t right = test->window - left - 1u;
  for (uint32_t n = 0; n < batches; ++n)
    for (uint32_t c = 0; c < channels; ++c)
      for (uint32_t h = 0; h < height; ++h)
        for (uint32_t w = 0; w < width; ++w) {
          const uint64_t x_index = tensor_offset(test->strides[0], n, c, h, w);
          const uint64_t dy_index = tensor_offset(test->strides[2], n, c, h, w);
          const uint64_t dx_index = tensor_offset(test->strides[3], n, c, h, w);
          float cross_sum = 0.0f;
          for (uint32_t out_c = 0; out_c < channels; ++out_c) {
            const uint32_t out_first = out_c > left ? out_c - left : 0u;
            const uint32_t out_last = out_c + right < channels
                                          ? out_c + right : channels - 1u;
            if (c < out_first || c > out_last)
              continue;
            const uint64_t out_x_index =
                tensor_offset(test->strides[0], n, out_c, h, w);
            const uint64_t out_dy_index =
                tensor_offset(test->strides[2], n, out_c, h, w);
            const float out_scale = normalization_scale(test, x, n, out_c, h, w);
            cross_sum += dy[out_dy_index] * x[out_x_index] *
                         powf(out_scale, -test->lrn_beta - 1.0f);
          }
          const float scale = normalization_scale(test, x, n, c, h, w);
          const float local = dy[dy_index] * powf(scale, -test->lrn_beta);
          const float derivative =
              local - ((2.0f * test->lrn_alpha * test->lrn_beta) /
                       (float)test->window) * x[x_index] * cross_sum;
          const float old_dx = beta == 0.0f ? 0.0f : beta * dx[dx_index];
          dx[dx_index] = alpha * derivative + old_dx;
        }
}

static void initialize_logical(const struct lrn_ref_case *test, float *buffer,
                               unsigned role, float scale, float offset) {
  for (uint32_t n = 0; n < test->dimensions[0]; ++n)
    for (uint32_t c = 0; c < test->dimensions[1]; ++c)
      for (uint32_t h = 0; h < test->dimensions[2]; ++h)
        for (uint32_t w = 0; w < test->dimensions[3]; ++w) {
          const uint64_t linear =
              (((uint64_t)n * test->dimensions[1] + c) * test->dimensions[2] + h) *
                  test->dimensions[3] + w;
          const uint64_t index =
              tensor_offset(test->strides[role], n, c, h, w);
          buffer[index] = offset + scale * (float)((linear * 7u + 3u) % 19u);
        }
}

static bool make_logical_mask(const struct lrn_ref_case *test, unsigned role,
                              uint8_t *mask, size_t span) {
  memset(mask, 0, span);
  for (uint32_t n = 0; n < test->dimensions[0]; ++n)
    for (uint32_t c = 0; c < test->dimensions[1]; ++c)
      for (uint32_t h = 0; h < test->dimensions[2]; ++h)
        for (uint32_t w = 0; w < test->dimensions[3]; ++w) {
          const uint64_t index =
              tensor_offset(test->strides[role], n, c, h, w);
          if (index >= span || mask[index])
            return false;
          mask[index] = 1;
        }
  return true;
}

static bool check_guards(const char *name, const float *buffer, size_t count,
                         const uint8_t *mask) {
  for (size_t index = 0; index < count; ++index)
    if (!mask[index] && buffer[index] != kGuard) {
      fprintf(stderr, "%s changed guard at element %zu: %.9g\n", name, index,
              buffer[index]);
      return false;
    }
  return true;
}

static uint64_t logical_fingerprint(const struct lrn_ref_case *test,
                                   unsigned role, const float *values) {
  uint64_t hash = UINT64_C(14695981039346656037);
  for (uint32_t n = 0; n < test->dimensions[0]; ++n)
    for (uint32_t c = 0; c < test->dimensions[1]; ++c)
      for (uint32_t h = 0; h < test->dimensions[2]; ++h)
        for (uint32_t w = 0; w < test->dimensions[3]; ++w) {
          const uint64_t index =
              tensor_offset(test->strides[role], n, c, h, w);
          uint32_t bits = 0;
          memcpy(&bits, &values[index], sizeof(bits));
          hash = (hash ^ bits) * UINT64_C(1099511628211);
        }
  return hash;
}

static float weighted_output(const struct lrn_ref_case *test, const float *x,
                             const float *dy) {
  const size_t y_count = tensor_span(test, 1) + LRN_GUARD_EXTRA;
  float *y = malloc(y_count * sizeof(*y));
  if (!y)
    return NAN;
  for (size_t i = 0; i < y_count; ++i)
    y[i] = kGuard;
  lrn_forward_reference(test, x, y, 1.0f, 0.0f);
  float loss = 0.0f;
  for (uint32_t n = 0; n < test->dimensions[0]; ++n)
    for (uint32_t c = 0; c < test->dimensions[1]; ++c)
      for (uint32_t h = 0; h < test->dimensions[2]; ++h)
        for (uint32_t w = 0; w < test->dimensions[3]; ++w) {
          const uint64_t yi = tensor_offset(test->strides[1], n, c, h, w);
          const uint64_t dyi = tensor_offset(test->strides[2], n, c, h, w);
          loss += y[yi] * dy[dyi];
        }
  free(y);
  return loss;
}

static bool run_case(struct lrn_ref_case test, const char *name,
                     uint64_t expected_forward, uint64_t expected_backward) {
  const size_t counts[4] = {tensor_span(&test, 0) + LRN_GUARD_EXTRA,
                            tensor_span(&test, 1) + LRN_GUARD_EXTRA,
                            tensor_span(&test, 2) + LRN_GUARD_EXTRA,
                            tensor_span(&test, 3) + LRN_GUARD_EXTRA};
  float *x = malloc(counts[0] * sizeof(float));
  float *y = malloc(counts[1] * sizeof(float));
  float *dy = malloc(counts[2] * sizeof(float));
  float *dx = malloc(counts[3] * sizeof(float));
  float *x_perturbed = malloc(counts[0] * sizeof(float));
  uint8_t *masks[4] = {0};
  bool ok = false;
  if (!x || !y || !dy || !dx || !x_perturbed)
    goto cleanup;
  for (unsigned role = 0; role < 4; ++role) {
    masks[role] = calloc(counts[role], sizeof(uint8_t));
    if (!masks[role] ||
        !make_logical_mask(&test, role, masks[role], counts[role]))
      goto cleanup;
  }
  for (unsigned role = 0; role < 4; ++role)
    for (size_t i = 0; i < counts[role]; ++i)
      if (role == 0)
        x[i] = kGuard;
      else if (role == 1) {
        y[i] = kGuard;
      } else if (role == 2)
        dy[i] = kGuard;
      else
        dx[i] = kGuard;
  initialize_logical(&test, x, 0, 0.00625f, -0.04375f);
  initialize_logical(&test, y, 1, 0.025f, -0.1f);
  initialize_logical(&test, dy, 2, 0.01875f, -0.075f);
  initialize_logical(&test, dx, 3, 0.0125f, 0.05f);

  lrn_forward_reference(&test, x, y, 0.7f, -0.2f);
  if (!check_guards("forward output", y, counts[1], masks[1]))
    goto cleanup;
  const uint64_t forward_fingerprint = logical_fingerprint(&test, 1, y);
  if (forward_fingerprint != expected_forward) {
    fprintf(stderr, "%s forward fingerprint %016llx expected %016llx\n", name,
            (unsigned long long)forward_fingerprint,
            (unsigned long long)expected_forward);
    goto cleanup;
  }

  lrn_backward_reference(&test, y, dy, x, dx, 0.85f, 0.35f);
  if (!check_guards("backward output", dx, counts[3], masks[3]))
    goto cleanup;
  const uint64_t backward_fingerprint = logical_fingerprint(&test, 3, dx);
  if (backward_fingerprint != expected_backward) {
    fprintf(stderr, "%s backward fingerprint %016llx expected %016llx\n", name,
            (unsigned long long)backward_fingerprint,
            (unsigned long long)expected_backward);
    goto cleanup;
  }

  memcpy(x_perturbed, x, counts[0] * sizeof(float));
  for (size_t i = 0; i < counts[3]; ++i)
    dx[i] = kGuard;
  for (uint32_t bn = 0; bn < test.dimensions[0]; ++bn)
    for (uint32_t ch = 0; ch < test.dimensions[1]; ++ch)
      for (uint32_t row = 0; row < test.dimensions[2]; ++row)
        for (uint32_t col = 0; col < test.dimensions[3]; ++col)
          dx[tensor_offset(test.strides[3], bn, ch, row, col)] = 0.0f;
  lrn_backward_reference(&test, y, dy, x, dx, 1.0f, 0.0f);
  const uint32_t n = test.dimensions[0] - 1u;
  const uint32_t c = test.dimensions[1] / 2u;
  const uint32_t h = test.dimensions[2] - 1u;
  const uint32_t w = test.dimensions[3] / 2u;
  const uint64_t xi = tensor_offset(test.strides[0], n, c, h, w);
  const uint64_t dxi = tensor_offset(test.strides[3], n, c, h, w);
  const float epsilon = 0.0005f;
  x_perturbed[xi] += epsilon;
  const float loss_plus = weighted_output(&test, x_perturbed, dy);
  x_perturbed[xi] -= 2.0f * epsilon;
  const float loss_minus = weighted_output(&test, x_perturbed, dy);
  const float numeric = (loss_plus - loss_minus) / (2.0f * epsilon);
  const float analytic = dx[dxi];
  const float error = fabsf(numeric - analytic);
  if (!isfinite(numeric) || error > 0.0015f * (1.0f + fabsf(analytic))) {
    fprintf(stderr, "%s finite-difference error %.9g (numeric %.9g, analytic %.9g)\n",
            name, error, numeric, analytic);
    goto cleanup;
  }
  printf("%s: fwd=%016llx bwd=%016llx, window %u finite-difference error %.3g\n",
         name, (unsigned long long)forward_fingerprint,
         (unsigned long long)backward_fingerprint, test.window, error);
  ok = true;

cleanup:
  for (unsigned role = 0; role < 4; ++role)
    free(masks[role]);
  free(x);
  free(y);
  free(dy);
  free(dx);
  free(x_perturbed);
  return ok;
}

#ifdef NVK_CUDNN_LRN_GPU_TEST
static bool compare_gpu_tensor(const char *name, const struct lrn_ref_case *test,
                               unsigned role, const float *actual,
                               const float *expected, float tolerance) {
  for (uint32_t n = 0; n < test->dimensions[0]; ++n)
    for (uint32_t c = 0; c < test->dimensions[1]; ++c)
      for (uint32_t h = 0; h < test->dimensions[2]; ++h)
        for (uint32_t w = 0; w < test->dimensions[3]; ++w) {
          const uint64_t index =
              tensor_offset(test->strides[role], n, c, h, w);
          const float error = fabsf(actual[index] - expected[index]);
          if (error > tolerance * (1.0f + fabsf(expected[index]))) {
            fprintf(stderr,
                    "%s mismatch at (%u,%u,%u,%u): GPU %.9g CPU %.9g error %.9g\n",
                    name, n, c, h, w, actual[index], expected[index], error);
            return false;
          }
        }
  return true;
}

static bool gpu_case(struct lrn_ref_case test, const char *name) {
  const size_t counts[4] = {tensor_span(&test, 0) + LRN_GUARD_EXTRA,
                            tensor_span(&test, 1) + LRN_GUARD_EXTRA,
                            tensor_span(&test, 2) + LRN_GUARD_EXTRA,
                            tensor_span(&test, 3) + LRN_GUARD_EXTRA};
  float *host[4] = {0};
  float *expected_y = NULL, *expected_dx = NULL, *actual_y = NULL, *actual_dx = NULL;
  float *device[4] = {0};
  uint8_t *masks[4] = {0};
  cudnnTensorDescriptor_t descriptors[4] = {0};
  cudnnHandle_t handle = NULL;
  cudnnLRNDescriptor_t norm = NULL;
  cudaStream_t stream = NULL;
  bool ok = false;
  for (unsigned role = 0; role < 4; ++role) {
    host[role] = malloc(counts[role] * sizeof(float));
    masks[role] = calloc(counts[role], sizeof(uint8_t));
    if (!host[role] || !masks[role] ||
        !make_logical_mask(&test, role, masks[role], counts[role]))
      goto cleanup;
    for (size_t i = 0; i < counts[role]; ++i)
      host[role][i] = kGuard;
    initialize_logical(&test, host[role], role,
                       role == 0 ? 0.00625f : role == 1 ? 0.025f :
                       role == 2 ? 0.01875f : 0.0125f,
                       role == 0 ? -0.04375f : role == 1 ? -0.1f :
                       role == 2 ? -0.075f : 0.05f);
    if (cudaMalloc((void **)&device[role], counts[role] * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(device[role], host[role], counts[role] * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess)
      goto cleanup;
    if (cudnnCreateTensorDescriptor(&descriptors[role]) != CUDNN_STATUS_SUCCESS ||
        cudnnSetTensor4dDescriptorEx(
            descriptors[role], CUDNN_DATA_FLOAT,
            (int)test.dimensions[0], (int)test.dimensions[1],
            (int)test.dimensions[2], (int)test.dimensions[3],
            (int)test.strides[role][0], (int)test.strides[role][1],
            (int)test.strides[role][2], (int)test.strides[role][3]) !=
            CUDNN_STATUS_SUCCESS)
      goto cleanup;
  }
  if (cudaStreamCreate(&stream) != cudaSuccess ||
      cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS ||
      cudnnSetStream(handle, stream) != CUDNN_STATUS_SUCCESS ||
      cudnnCreateLRNDescriptor(&norm) != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  unsigned default_window = 0;
  double default_alpha = 0.0, default_beta = 0.0, default_k = 0.0;
  if (cudnnGetLRNDescriptor(norm, &default_window, &default_alpha,
                            &default_beta, &default_k) != CUDNN_STATUS_SUCCESS ||
      default_window != 5 || default_alpha != 1.0e-4 ||
      default_beta != 0.75 || default_k != 2.0 ||
      cudnnSetLRNDescriptor(norm, CUDNN_LRN_MAX_N + 1u, test.lrn_alpha,
                            test.lrn_beta, test.lrn_k) != CUDNN_STATUS_BAD_PARAM ||
      cudnnSetLRNDescriptor(norm, test.window, test.lrn_alpha,
                            test.lrn_beta, test.lrn_k) != CUDNN_STATUS_SUCCESS)
    goto cleanup;

  expected_y = malloc(counts[1] * sizeof(float));
  expected_dx = malloc(counts[3] * sizeof(float));
  actual_y = malloc(counts[1] * sizeof(float));
  actual_dx = malloc(counts[3] * sizeof(float));
  if (!expected_y || !expected_dx || !actual_y || !actual_dx)
    goto cleanup;
  memcpy(expected_y, host[1], counts[1] * sizeof(float));
  lrn_forward_reference(&test, host[0], expected_y, 0.7f, -0.2f);
  const float forward_alpha = 0.7f, forward_beta = -0.2f;
  if (cudnnLRNCrossChannelForward(
          handle, norm, CUDNN_LRN_CROSS_CHANNEL_DIM1, &forward_alpha,
          descriptors[0], device[0], &forward_beta, descriptors[1], device[1]) !=
      CUDNN_STATUS_SUCCESS ||
      cudaStreamSynchronize(stream) != cudaSuccess ||
      cudaMemcpy(actual_y, device[1], counts[1] * sizeof(float),
                 cudaMemcpyDeviceToHost) != cudaSuccess ||
      !compare_gpu_tensor("forward", &test, 1, actual_y, expected_y, 3e-5f) ||
      !check_guards("GPU forward output", actual_y, counts[1], masks[1]))
    goto cleanup;

  memcpy(expected_dx, host[3], counts[3] * sizeof(float));
  lrn_backward_reference(&test, expected_y, host[2], host[0], expected_dx,
                         0.85f, 0.35f);
  const float backward_alpha = 0.85f, backward_beta = 0.35f;
  if (cudnnLRNCrossChannelBackward(
          handle, norm, CUDNN_LRN_CROSS_CHANNEL_DIM1, &backward_alpha,
          descriptors[1], device[1], descriptors[2], device[2], descriptors[0],
          device[0], &backward_beta, descriptors[3], device[3]) !=
      CUDNN_STATUS_SUCCESS ||
      cudaStreamSynchronize(stream) != cudaSuccess ||
      cudaMemcpy(actual_dx, device[3], counts[3] * sizeof(float),
                 cudaMemcpyDeviceToHost) != cudaSuccess ||
      !compare_gpu_tensor("backward", &test, 3, actual_dx, expected_dx, 3e-5f) ||
      !check_guards("GPU backward output", actual_dx, counts[3], masks[3]))
    goto cleanup;
  printf("%s sm_86 API comparison passed with independent tensor strides\n", name);
  ok = true;

cleanup:
  if (stream)
    (void)cudaStreamSynchronize(stream);
  for (unsigned role = 0; role < 4; ++role) {
    if (device[role])
      (void)cudaFree(device[role]);
    if (descriptors[role])
      (void)cudnnDestroyTensorDescriptor(descriptors[role]);
    free(host[role]);
    free(masks[role]);
  }
  free(expected_y);
  free(expected_dx);
  free(actual_y);
  free(actual_dx);
  if (norm)
    (void)cudnnDestroyLRNDescriptor(norm);
  if (handle)
    (void)cudnnDestroy(handle);
  if (stream)
    (void)cudaStreamDestroy(stream);
  return ok;
}
#endif

int main(void) {
  const struct lrn_ref_case even_window = {
      .dimensions = {2, 5, 2, 3},
      .strides = {{85, 17, 6, 1}, {91, 20, 7, 1},
                  {103, 23, 8, 2}, {99, 21, 8, 1}},
      .window = 4, .lrn_alpha = 0.0003f, .lrn_beta = 0.73f, .lrn_k = 1.75f};
  const struct lrn_ref_case odd_window = {
      .dimensions = {1, 3, 2, 4},
      .strides = {{30, 8, 4, 1}, {34, 10, 5, 1},
                  {38, 12, 7, 2}, {40, 11, 6, 1}},
      .window = 3, .lrn_alpha = 0.0002f, .lrn_beta = 0.61f, .lrn_k = 1.25f};
  if (!run_case(even_window, "rank4-even-window",
                UINT64_C(0x4c517894ed72b780), UINT64_C(0x93ae7f9ca99435dd)) ||
      !run_case(odd_window, "rank4-odd-window",
                UINT64_C(0xd49da6e7476ea444), UINT64_C(0xb94ed53fa9a606a7)))
    return 1;
#ifdef NVK_CUDNN_LRN_GPU_TEST
  if (!gpu_case(even_window, "rank4-even-window") ||
      !gpu_case(odd_window, "rank4-odd-window"))
    return 1;
#endif
  puts("cuDNN LRN CPU reference passed");
  return 0;
}
