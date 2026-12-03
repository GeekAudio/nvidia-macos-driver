#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DIVNORM_CANARY (-731.25f)
enum { DIVNORM_RANK = 4, DIVNORM_LOGICAL_COUNT = 2 * 2 * 3 * 4 };

struct divnorm_layout_case {
  const char *name;
  int dimensions[DIVNORM_RANK]; /* N,C,H,W */
  int strides[DIVNORM_RANK];
};

struct divnorm_host_case {
  size_t logical_count;
  size_t span_elements;
  size_t span_bytes;
  float *x;
  float *means;
  float *prior_y;
  float *dy;
  float *prior_dx;
  float *prior_dmeans;
  float *out_a;
  float *out_b;
  float *expected_inplace;
  float *inplace_output;
  float *dx_output;
  float *dmeans_output;
  float *dx_null_output;
  unsigned char *logical_mask;
};

static int check_cuda(cudaError_t status,
                      const char *layout, const char *operation) {
  if (status == cudaSuccess)
    return 1;
  fprintf(stderr, "DIVNORM_EXTENDED_FAIL layout=%s op=%s error=%s\n",
          layout, operation, cudaGetErrorString(status));
  return 0;
}

static int check_cudnn(const struct divnorm_layout_case *layout,
                       cudnnStatus_t status, const char *operation) {
  if (status == CUDNN_STATUS_SUCCESS)
    return 1;
  fprintf(stderr,
          "DIVNORM_EXTENDED_FAIL layout=%s op=%s cudnn=%s (%d)\n",
          layout->name, operation,
          cudnnGetErrorString(status), (int)status);
  return 0;
}

static size_t tensor_span_elements(const struct divnorm_layout_case *layout) {
  size_t span = 1;
  for (size_t axis = 0; axis < DIVNORM_RANK; ++axis)
    span += (size_t)(layout->dimensions[axis] - 1) *
            (size_t)layout->strides[axis];
  return span;
}

static size_t logical_offset(const struct divnorm_layout_case *layout,
                             size_t linear) {
  size_t w = linear % (size_t)layout->dimensions[3];
  linear /= (size_t)layout->dimensions[3];
  size_t h = linear % (size_t)layout->dimensions[2];
  linear /= (size_t)layout->dimensions[2];
  size_t c = linear % (size_t)layout->dimensions[1];
  size_t n = linear / (size_t)layout->dimensions[1];
  return n * (size_t)layout->strides[0] +
         c * (size_t)layout->strides[1] +
         h * (size_t)layout->strides[2] +
         w * (size_t)layout->strides[3];
}

static void initialize_host_case(const struct divnorm_layout_case *layout,
                                 struct divnorm_host_case *host) {
  memset(host, 0, sizeof(*host));
  host->logical_count = DIVNORM_LOGICAL_COUNT;
  host->span_elements = tensor_span_elements(layout);
  host->span_bytes = host->span_elements * sizeof(float);
#define ALLOC_FIELD(field, type)                                                \
  host->field = (type *)calloc(host->span_elements, sizeof(type))
  ALLOC_FIELD(x, float);
  ALLOC_FIELD(means, float);
  ALLOC_FIELD(prior_y, float);
  ALLOC_FIELD(dy, float);
  ALLOC_FIELD(prior_dx, float);
  ALLOC_FIELD(prior_dmeans, float);
  ALLOC_FIELD(out_a, float);
  ALLOC_FIELD(out_b, float);
  ALLOC_FIELD(expected_inplace, float);
  ALLOC_FIELD(inplace_output, float);
  ALLOC_FIELD(dx_output, float);
  ALLOC_FIELD(dmeans_output, float);
  ALLOC_FIELD(dx_null_output, float);
  ALLOC_FIELD(logical_mask, unsigned char);
#undef ALLOC_FIELD
  for (size_t offset = 0; offset < host->span_elements; ++offset) {
    host->x[offset] = DIVNORM_CANARY;
    host->means[offset] = DIVNORM_CANARY;
    host->prior_y[offset] = DIVNORM_CANARY;
    host->dy[offset] = DIVNORM_CANARY;
    host->prior_dx[offset] = DIVNORM_CANARY;
    host->prior_dmeans[offset] = DIVNORM_CANARY;
    host->expected_inplace[offset] = DIVNORM_CANARY;
  }
  for (size_t linear = 0; linear < host->logical_count; ++linear) {
    const size_t offset = logical_offset(layout, linear);
    const float group = (float)(linear / 12u);
    host->logical_mask[offset] = 1;
    host->x[offset] = 0.19f + 0.071f * (float)(linear % 17u) +
                      0.13f * group;
    /* Non-zero, spatially varying user-provided means; not a local average. */
    host->means[offset] = -0.21f + 0.037f * (float)(linear % 9u) -
                          0.08f * (float)(linear / 24u);
    host->prior_y[offset] = 0.33f - 0.025f * (float)(linear % 8u);
    host->dy[offset] = -0.18f + 0.047f * (float)(linear % 11u) +
                       0.06f * group;
    host->prior_dx[offset] = -0.12f + 0.019f * (float)(linear % 7u);
    host->prior_dmeans[offset] = 0.16f - 0.013f * (float)(linear % 6u);
    host->expected_inplace[offset] = host->x[offset];
  }
}

static int host_case_allocated(const struct divnorm_host_case *host) {
  return host->x && host->means && host->prior_y && host->dy &&
         host->prior_dx && host->prior_dmeans && host->out_a && host->out_b &&
         host->expected_inplace && host->inplace_output && host->dx_output &&
         host->dmeans_output && host->dx_null_output && host->logical_mask;
}

static void destroy_host_case(struct divnorm_host_case *host) {
  free(host->x);
  free(host->means);
  free(host->prior_y);
  free(host->dy);
  free(host->prior_dx);
  free(host->prior_dmeans);
  free(host->out_a);
  free(host->out_b);
  free(host->expected_inplace);
  free(host->inplace_output);
  free(host->dx_output);
  free(host->dmeans_output);
  free(host->dx_null_output);
  free(host->logical_mask);
  memset(host, 0, sizeof(*host));
}

static int allocate_device(void **pointer, size_t bytes,
                           const struct divnorm_layout_case *layout,
                           const char *name) {
  return check_cuda(cudaMalloc(pointer, bytes), layout->name,
                    name);
}

static int copy_to_device(void *destination, const void *source, size_t bytes,
                          const struct divnorm_layout_case *layout,
                          const char *name) {
  return check_cuda(cudaMemcpy(destination, source, bytes,
                               cudaMemcpyHostToDevice),
                    layout->name, name);
}

static int copy_from_device(void *destination, const void *source, size_t bytes,
                            const struct divnorm_layout_case *layout,
                            const char *name) {
  return check_cuda(cudaMemcpy(destination, source, bytes,
                               cudaMemcpyDeviceToHost),
                    layout->name, name);
}

static int poison_scratch(void *temp, void *temp2, size_t bytes,
                          unsigned char byte, const struct divnorm_layout_case *layout,
                          const char *phase) {
  if (!check_cuda(cudaMemset(temp, byte, bytes), layout->name,
                  "poison temp") ||
      !check_cuda(cudaMemset(temp2, (unsigned char)(byte ^ 0x5au), bytes),
                  layout->name, "poison temp2"))
    return 0;
  printf("DIVNORM_EXTENDED_SCRATCH layout=%s phase=%s poison=0x%02x\n",
         layout->name, phase, byte);
  return 1;
}

static int validate_output(const float *values,
                           const struct divnorm_layout_case *layout,
                           const struct divnorm_host_case *host) {
  for (size_t offset = 0; offset < host->span_elements; ++offset) {
    if (!host->logical_mask[offset] && values[offset] != DIVNORM_CANARY)
      return 0;
  }
  for (size_t linear = 0; linear < host->logical_count; ++linear) {
    const size_t offset = logical_offset(layout, linear);
    if (!isfinite(values[offset]))
      return 0;
  }
  return 1;
}

static int compare_logical(const float *left, const float *right,
                           const struct divnorm_layout_case *layout,
                           const struct divnorm_host_case *host,
                           float tolerance, float *max_error) {
  float maximum = 0.0f;
  for (size_t offset = 0; offset < host->span_elements; ++offset) {
    if (!host->logical_mask[offset] &&
        (left[offset] != DIVNORM_CANARY || right[offset] != DIVNORM_CANARY))
      return 0;
  }
  for (size_t linear = 0; linear < host->logical_count; ++linear) {
    const size_t offset = logical_offset(layout, linear);
    float error = fabsf(left[offset] - right[offset]);
    if (!isfinite(left[offset]) || !isfinite(right[offset]))
      return 0;
    if (error > maximum)
      maximum = error;
    if (error > tolerance)
      return 0;
  }
  if (max_error)
    *max_error = maximum;
  return 1;
}

static void print_logical_values(const char *name, const float *values,
                                 const struct divnorm_layout_case *layout,
                                 const struct divnorm_host_case *host) {
  printf(" %s=", name);
  for (size_t linear = 0; linear < host->logical_count; ++linear) {
    const size_t offset = logical_offset(layout, linear);
    printf("%s%.9g", linear ? "," : "", values[offset]);
  }
}

static int run_layout_case(const struct divnorm_layout_case *layout) {
  int ok = 0;
  struct divnorm_host_case host;
  initialize_host_case(layout, &host);
  if (!host_case_allocated(&host)) {
    fprintf(stderr, "DIVNORM_EXTENDED_FAIL layout=%s op=host-alloc\n",
            layout->name);
    destroy_host_case(&host);
    return 0;
  }

  cudnnHandle_t handle = NULL;
  cudnnLRNDescriptor_t norm = NULL;
  cudnnTensorDescriptor_t tensor = NULL;
  void *device_x = NULL, *device_inplace = NULL, *device_means = NULL;
  void *device_y = NULL, *device_dy = NULL, *device_dx = NULL;
  void *device_dmeans = NULL, *device_temp = NULL, *device_temp2 = NULL;
  const float alpha = 0.73f, beta = 0.31f;
  const unsigned window = 3;
  const double lrn_alpha = 0.8, lrn_beta = 0.63, lrn_k = 0.17;
  const size_t bytes = host.span_bytes;

  if (!check_cudnn(layout, cudnnCreate(&handle), "cudnnCreate") ||
      !check_cudnn(layout, cudnnCreateLRNDescriptor(&norm),
                   "cudnnCreateLRNDescriptor") ||
      !check_cudnn(layout,
                   cudnnSetLRNDescriptor(norm, window, lrn_alpha, lrn_beta,
                                            lrn_k),
                   "cudnnSetLRNDescriptor") ||
      !check_cudnn(layout, cudnnCreateTensorDescriptor(&tensor),
                   "cudnnCreateTensorDescriptor") ||
      !check_cudnn(layout,
                   cudnnSetTensorNdDescriptor(
                       tensor, CUDNN_DATA_FLOAT, DIVNORM_RANK,
                       layout->dimensions, layout->strides),
                   "cudnnSetTensorNdDescriptor"))
    goto cleanup;

#define ALLOC_DEVICE(name, pointer)                                             \
  do {                                                                          \
    if (!allocate_device(&(pointer), bytes, layout, name))                 \
      goto cleanup;                                                             \
  } while (0)
  ALLOC_DEVICE("cudaMalloc x", device_x);
  ALLOC_DEVICE("cudaMalloc in-place x/y", device_inplace);
  ALLOC_DEVICE("cudaMalloc means", device_means);
  ALLOC_DEVICE("cudaMalloc y", device_y);
  ALLOC_DEVICE("cudaMalloc dy", device_dy);
  ALLOC_DEVICE("cudaMalloc dx", device_dx);
  ALLOC_DEVICE("cudaMalloc dMeans", device_dmeans);
  ALLOC_DEVICE("cudaMalloc temp", device_temp);
  ALLOC_DEVICE("cudaMalloc temp2", device_temp2);
#undef ALLOC_DEVICE

  if (!copy_to_device(device_x, host.x, bytes, layout, "copy x") ||
      !copy_to_device(device_inplace, host.x, bytes, layout,
                      "copy in-place x") ||
      !copy_to_device(device_means, host.means, bytes, layout,
                      "copy means") ||
      !copy_to_device(device_dy, host.dy, bytes, layout, "copy dy") ||
      !copy_to_device(device_dx, host.prior_dx, bytes, layout,
                      "copy prior dx") ||
      !copy_to_device(device_dmeans, host.prior_dmeans, bytes, layout,
                      "copy prior dMeans"))
    goto cleanup;

  /* Forward must overwrite valid scratch elements, regardless of their old
   * contents. Repeat with a different poison and compare exact results. */
  if (!copy_to_device(device_y, host.prior_y, bytes, layout,
                      "copy prior y A") ||
      !poison_scratch(device_temp, device_temp2, bytes, 0xA7, layout,
                      "forward-a") ||
      !check_cudnn(layout,
                   cudnnDivisiveNormalizationForward(handle, norm,
                                        CUDNN_DIVNORM_PRECOMPUTED_MEANS,
                                        &alpha, tensor, device_x, device_means,
                                        device_temp, device_temp2, &beta, tensor,
                                        device_y),
                   "cudnnDivisiveNormalizationForward(varied means, poison A)") ||
      !check_cuda(cudaDeviceSynchronize(), layout->name,
                  "sync forward A") ||
      !copy_from_device(host.out_a, device_y, bytes, layout,
                       "copy forward A") ||
      !copy_to_device(device_y, host.prior_y, bytes, layout,
                      "restore prior y B") ||
      !poison_scratch(device_temp, device_temp2, bytes, 0x39, layout,
                      "forward-b") ||
      !check_cudnn(layout,
                   cudnnDivisiveNormalizationForward(handle, norm,
                                        CUDNN_DIVNORM_PRECOMPUTED_MEANS,
                                        &alpha, tensor, device_x, device_means,
                                        device_temp, device_temp2, &beta, tensor,
                                        device_y),
                   "cudnnDivisiveNormalizationForward(varied means, poison B)") ||
      !check_cuda(cudaDeviceSynchronize(), layout->name,
                  "sync forward B") ||
      !copy_from_device(host.out_b, device_y, bytes, layout,
                       "copy forward B"))
    goto cleanup;
  float scratch_forward_error = 0.0f;
  if (!compare_logical(host.out_a, host.out_b, layout, &host, 0.0f,
                       &scratch_forward_error)) {
    fprintf(stderr,
            "DIVNORM_EXTENDED_FAIL layout=%s op=forward-scratch-dependence\n",
            layout->name);
    goto cleanup;
  }

  /* Public API permits x==y when their strides match. Compare it against the
   * same call with the original x also supplied as prior destination y. */
  if (!copy_to_device(device_y, host.expected_inplace, bytes, layout,
                      "copy prior y=x") ||
      !poison_scratch(device_temp, device_temp2, bytes, 0x61, layout,
                      "inplace-reference") ||
      !check_cudnn(layout,
                   cudnnDivisiveNormalizationForward(handle, norm,
                                        CUDNN_DIVNORM_PRECOMPUTED_MEANS,
                                        &alpha, tensor, device_x, device_means,
                                        device_temp, device_temp2, &beta, tensor,
                                        device_y),
                   "cudnnDivisiveNormalizationForward(in-place reference)") ||
      !check_cuda(cudaDeviceSynchronize(), layout->name,
                  "sync in-place reference") ||
      !copy_from_device(host.expected_inplace, device_y, bytes, layout,
                       "copy in-place reference") ||
      !copy_to_device(device_inplace, host.x, bytes, layout,
                      "restore x for in-place forward") ||
      !poison_scratch(device_temp, device_temp2, bytes, 0xD2, layout,
                      "inplace-output") ||
      !check_cudnn(layout,
                   cudnnDivisiveNormalizationForward(handle, norm,
                                        CUDNN_DIVNORM_PRECOMPUTED_MEANS,
                                        &alpha, tensor, device_inplace,
                                        device_means, device_temp, device_temp2,
                                        &beta, tensor, device_inplace),
                   "cudnnDivisiveNormalizationForward(x==y)") ||
      !check_cuda(cudaDeviceSynchronize(), layout->name,
                  "sync in-place output") ||
      !copy_from_device(host.inplace_output, device_inplace, bytes, layout,
                       "copy in-place output"))
    goto cleanup;
  float inplace_error = 0.0f;
  if (!compare_logical(host.expected_inplace, host.inplace_output, layout, &host,
                       2.0e-6f, &inplace_error)) {
    fprintf(stderr,
            "DIVNORM_EXTENDED_FAIL layout=%s op=in-place-mismatch\n",
            layout->name);
    goto cleanup;
  }

  /* Backward recomputes both scratch tensors. A NULL dMeans must leave dx
   * numerically identical to the call that writes dMeans. */
  if (!copy_to_device(device_dx, host.prior_dx, bytes, layout,
                      "restore prior dx A") ||
      !copy_to_device(device_dmeans, host.prior_dmeans, bytes, layout,
                      "restore prior dMeans A") ||
      !poison_scratch(device_temp, device_temp2, bytes, 0xE3, layout,
                      "backward-a") ||
      !check_cudnn(layout,
                   cudnnDivisiveNormalizationBackward(handle, norm,
                                         CUDNN_DIVNORM_PRECOMPUTED_MEANS,
                                         &alpha, tensor, device_x, device_means,
                                         device_dy, device_temp, device_temp2,
                                         &beta, tensor, device_dx, device_dmeans),
                   "cudnnDivisiveNormalizationBackward(dMeans output)") ||
      !check_cuda(cudaDeviceSynchronize(), layout->name,
                  "sync backward output") ||
      !copy_from_device(host.dx_output, device_dx, bytes, layout,
                       "copy dx output") ||
      !copy_from_device(host.dmeans_output, device_dmeans, bytes, layout,
                       "copy dMeans output") ||
      !copy_to_device(device_dx, host.prior_dx, bytes, layout,
                      "restore prior dx for nullable dMeans") ||
      !poison_scratch(device_temp, device_temp2, bytes, 0x4B, layout,
                      "backward-b") ||
      !check_cudnn(layout,
                   cudnnDivisiveNormalizationBackward(handle, norm,
                                         CUDNN_DIVNORM_PRECOMPUTED_MEANS,
                                         &alpha, tensor, device_x, device_means,
                                         device_dy, device_temp, device_temp2,
                                         &beta, tensor, device_dx, NULL),
                   "cudnnDivisiveNormalizationBackward(dMeans=NULL)") ||
      !check_cuda(cudaDeviceSynchronize(), layout->name,
                  "sync backward nullable dMeans") ||
      !copy_from_device(host.dx_null_output, device_dx, bytes, layout,
                       "copy dx with nullable dMeans"))
    goto cleanup;
  float nullable_error = 0.0f;
  if (!compare_logical(host.dx_output, host.dx_null_output, layout, &host,
                       0.0f, &nullable_error) ||
      !validate_output(host.dx_output, layout, &host) ||
      !validate_output(host.dmeans_output, layout, &host)) {
    fprintf(stderr,
            "DIVNORM_EXTENDED_FAIL layout=%s op=nullable-dMeans-or-padding\n",
            layout->name);
    goto cleanup;
  }

  printf("DIVNORM_EXTENDED_RESULT layout=%s dims=2,2,3,4 strides=%d,%d,%d,%d "
         "alpha=%.9g beta=%.9g lrnN=%u lrnAlpha=%.9g lrnBeta=%.9g lrnK=%.9g "
         "max_forward_scratch_error=%.9g max_inplace_error=%.9g "
         "max_nullable_dMeans_dx_error=%.9g",
         layout->name, layout->strides[0], layout->strides[1],
         layout->strides[2], layout->strides[3], alpha, beta, window,
         lrn_alpha, lrn_beta, lrn_k, scratch_forward_error, inplace_error,
         nullable_error);
  print_logical_values("y", host.out_a, layout, &host);
  print_logical_values("dx", host.dx_output, layout, &host);
  print_logical_values("dMeans", host.dmeans_output, layout, &host);
  putchar('\n');
  ok = 1;

cleanup:
#define FREE_DEVICE(pointer)                                                   \
  do {                                                                         \
    if (pointer)                                                               \
      (void)cudaFree(pointer);                                                 \
  } while (0)
  FREE_DEVICE(device_temp2);
  FREE_DEVICE(device_temp);
  FREE_DEVICE(device_dmeans);
  FREE_DEVICE(device_dx);
  FREE_DEVICE(device_dy);
  FREE_DEVICE(device_y);
  FREE_DEVICE(device_means);
  FREE_DEVICE(device_inplace);
  FREE_DEVICE(device_x);
#undef FREE_DEVICE
  if (tensor)
    (void)cudnnDestroyTensorDescriptor(tensor);
  if (norm)
    (void)cudnnDestroyLRNDescriptor(norm);
  if (handle)
    (void)cudnnDestroy(handle);
  destroy_host_case(&host);
  return ok;
}

int main(void) {
  static const struct divnorm_layout_case layouts[] = {
      {.name = "stride_a", .dimensions = {2, 2, 3, 4},
       .strides = {80, 24, 6, 1}},
      {.name = "stride_b", .dimensions = {2, 2, 3, 4},
       .strides = {96, 32, 8, 2}},
  };
  for (size_t index = 0; index < sizeof(layouts) / sizeof(layouts[0]);
       ++index) {
    if (!run_layout_case(&layouts[index]))
      return 1;
  }
  return 0;
}
