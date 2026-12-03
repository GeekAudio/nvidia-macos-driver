#include "curand.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(curandRngType_t) == sizeof(int),
               "official cuRAND enum ABI uses int-sized enums");
_Static_assert(CURAND_RNG_PSEUDO_PHILOX4_32_10 == 161,
               "official cuRAND Philox generator enum value");
_Static_assert(CURAND_STATUS_SUCCESS == 0 &&
                   CURAND_STATUS_INITIALIZATION_FAILED == 203 &&
                   CURAND_STATUS_INTERNAL_ERROR == 999,
               "official cuRAND status enum values");

#define CHECK_CUDA(call) do { \
  cudaError_t check_error = (call); \
  if (check_error != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s -> CUDA error %d\n", __FILE__, __LINE__, \
            #call, (int)check_error); \
    goto cleanup; \
  } \
} while (0)

#define CHECK_CURAND(call) do { \
  curandStatus_t check_status = (call); \
  if (check_status != CURAND_STATUS_SUCCESS) { \
    fprintf(stderr, "%s:%d: %s -> cuRAND status %d\n", __FILE__, __LINE__, \
            #call, (int)check_status); \
    goto cleanup; \
  } \
} while (0)

static uint32_t philox_word_reference(uint64_t index, uint64_t seed) {
  uint32_t x = (uint32_t)(index >> 2);
  uint32_t y = (uint32_t)(index >> 34);
  uint32_t z = 0;
  uint32_t w = 0;
  uint32_t key_lo = (uint32_t)seed;
  uint32_t key_hi = (uint32_t)(seed >> 32);
  for (unsigned round = 0; round < 10; ++round) {
    const uint64_t product_x = UINT64_C(0xd2511f53) * x;
    const uint64_t product_z = UINT64_C(0xcd9e8d57) * z;
    const uint32_t next_x = (uint32_t)(product_z >> 32) ^ y ^ key_lo;
    const uint32_t next_y = (uint32_t)product_z;
    const uint32_t next_z = (uint32_t)(product_x >> 32) ^ w ^ key_hi;
    const uint32_t next_w = (uint32_t)product_x;
    x = next_x;
    y = next_y;
    z = next_z;
    w = next_w;
    key_lo += UINT32_C(0x9e3779b9);
    key_hi += UINT32_C(0xbb67ae85);
  }
  switch (index & 3u) {
  case 0: return x;
  case 1: return y;
  case 2: return z;
  default: return w;
  }
}

static double uniform_double_reference(uint64_t output_index, uint64_t seed) {
  const uint64_t bits =
      ((uint64_t)(philox_word_reference(output_index * 2u, seed) >> 5) << 26) |
      (philox_word_reference(output_index * 2u + 1u, seed) >> 6);
  return ((double)bits + 1.0) * 0x1.0p-53;
}

static int run_reference_vector(void) {
  const uint32_t expected[4] = {
      UINT32_C(0x6627e8d5), UINT32_C(0xe169c58d),
      UINT32_C(0xbc57ac4c), UINT32_C(0x9b00dbd8)};
  for (uint64_t index = 0; index < 4; ++index) {
    if (philox_word_reference(index, 0) != expected[index]) {
      fprintf(stderr, "CPU Philox4x32-10 known-answer vector mismatch at %llu\n",
              (unsigned long long)index);
      return 1;
    }
  }
  const double expected_double = 0x1.989fa370b4e2ep-2;
  if (uniform_double_reference(0, 0) != expected_double) {
    fprintf(stderr, "CPU Philox double-uniform conversion vector mismatch\n");
    return 1;
  }
  puts("PASS: CPU Philox4x32-10 zero-counter known-answer vector");
  return 0;
}

int main(int argc, char **argv) {
  curandStatus_t (CURANDAPI *normal_double_signature)(curandGenerator_t,
                                                      double *, size_t,
                                                      double, double) =
      curandGenerateNormalDouble;
  curandStatus_t (CURANDAPI *lognormal_signature)(curandGenerator_t, float *,
                                                  size_t, float, float) =
      curandGenerateLogNormal;
  curandStatus_t (CURANDAPI *lognormal_double_signature)(curandGenerator_t,
                                                          double *, size_t,
                                                          double, double) =
      curandGenerateLogNormalDouble;
  (void)normal_double_signature;
  (void)lognormal_signature;
  (void)lognormal_double_signature;
  if (argc == 2 && strcmp(argv[1], "--reference-only") == 0)
    return run_reference_vector();
  if (argc != 1) {
    fprintf(stderr, "usage: %s [--reference-only]\n", argv[0]);
    return 2;
  }
  enum {
    COUNT = 64,
    OFFSET = 7,
    BASE_COUNT = COUNT + OFFSET,
    NORMAL_COUNT = 8192
  };
  const uint32_t canary_before = UINT32_C(0xa55a5aa5);
  const uint32_t canary_after = UINT32_C(0x5aa5a55a);
  const uint32_t expected_zero_seed[4] = {
      UINT32_C(0x6627e8d5), UINT32_C(0xe169c58d),
      UINT32_C(0xbc57ac4c), UINT32_C(0x9b00dbd8)};
  curandGenerator_t generator = NULL;
  cudaStream_t stream = NULL;
  unsigned int *device_words = NULL;
  float *device_uniform = NULL;
  double *device_uniform_double = NULL;
  float *device_normal = NULL;
  double *device_normal_double = NULL;
  float *device_lognormal = NULL;
  double *device_lognormal_double = NULL;
  uint32_t guarded[BASE_COUNT + 2];
  uint32_t alternate[COUNT];
  float uniform[COUNT];
  double uniform_double[COUNT + 2];
  double double_offset_value;
  float normal[NORMAL_COUNT];
  float normal_repeat[NORMAL_COUNT];
  double normal_double[NORMAL_COUNT];
  double normal_double_repeat[NORMAL_COUNT];
  float lognormal[NORMAL_COUNT];
  double lognormal_double[NORMAL_COUNT];
  double lognormal_double_repeat[NORMAL_COUNT];
  int exit_code = 1;

  int device = 0, major = 0, minor = 0;
  CHECK_CUDA(cudaGetDevice(&device));
  CHECK_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                    device));
  CHECK_CUDA(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                                    device));
  if (major != 8 || minor != 6) {
    fprintf(stderr, "expected RTX 3080 sm_86 test device; got sm_%d%d\n",
            major, minor);
    goto cleanup;
  }

  CHECK_CUDA(cudaMalloc((void **)&device_words, sizeof(guarded)));
  CHECK_CUDA(cudaMalloc((void **)&device_uniform, sizeof(uniform)));
  CHECK_CUDA(cudaMalloc((void **)&device_uniform_double,
                        sizeof(uniform_double)));
  CHECK_CUDA(cudaMalloc((void **)&device_normal, sizeof(normal)));
  CHECK_CUDA(cudaMalloc((void **)&device_normal_double,
                        sizeof(normal_double)));
  CHECK_CUDA(cudaMalloc((void **)&device_lognormal, sizeof(lognormal)));
  CHECK_CUDA(cudaMalloc((void **)&device_lognormal_double,
                        sizeof(lognormal_double)));
  CHECK_CURAND(curandCreateGenerator(&generator,
                                     CURAND_RNG_PSEUDO_PHILOX4_32_10));
  CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(generator, 0));
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));

  for (size_t i = 0; i < BASE_COUNT + 2; ++i)
    guarded[i] = UINT32_C(0xdeadbeef);
  guarded[0] = canary_before;
  guarded[BASE_COUNT + 1] = canary_after;
  CHECK_CUDA(cudaMemcpy(device_words, guarded, sizeof(guarded),
                        cudaMemcpyHostToDevice));
  CHECK_CURAND(curandGenerate(generator, device_words + 1, BASE_COUNT));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(guarded, device_words, sizeof(guarded),
                        cudaMemcpyDeviceToHost));
  if (guarded[0] != canary_before || guarded[BASE_COUNT + 1] != canary_after) {
    fprintf(stderr, "curandGenerate wrote outside the requested output span\n");
    goto cleanup;
  }
  if (memcmp(&guarded[1], expected_zero_seed, sizeof(expected_zero_seed)) != 0) {
    fprintf(stderr, "Philox4x32-10 zero-counter known-answer vector mismatch\n");
    goto cleanup;
  }
  for (size_t i = 0; i < COUNT; ++i) {
    if (guarded[i + 1] != philox_word_reference(i, 0)) {
      fprintf(stderr, "Philox reference mismatch at output %zu\n", i);
      goto cleanup;
    }
  }

  const uint64_t double_canary_before = UINT64_C(0x3fe123456789abcd);
  const uint64_t double_canary_after = UINT64_C(0x3feabcdef0123456);
  for (size_t i = 0; i < COUNT + 2; ++i)
    uniform_double[i] = -99.0;
  memcpy(&uniform_double[0], &double_canary_before,
         sizeof(double_canary_before));
  memcpy(&uniform_double[COUNT + 1], &double_canary_after,
         sizeof(double_canary_after));
  CHECK_CUDA(cudaMemcpy(device_uniform_double, uniform_double,
                        sizeof(uniform_double), cudaMemcpyHostToDevice));
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGenerateUniformDouble(generator, device_uniform_double + 1,
                                           COUNT));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(uniform_double, device_uniform_double,
                        sizeof(uniform_double), cudaMemcpyDeviceToHost));
  uint64_t actual_canary = 0;
  memcpy(&actual_canary, &uniform_double[0], sizeof(actual_canary));
  if (actual_canary != double_canary_before) {
    fprintf(stderr, "curandGenerateUniformDouble overwrote its leading guard\n");
    goto cleanup;
  }
  memcpy(&actual_canary, &uniform_double[COUNT + 1], sizeof(actual_canary));
  if (actual_canary != double_canary_after) {
    fprintf(stderr, "curandGenerateUniformDouble overwrote its trailing guard\n");
    goto cleanup;
  }
  for (size_t i = 0; i < COUNT; ++i) {
    const double expected = uniform_double_reference(i, 0);
    if (!(uniform_double[i + 1] > 0.0 && uniform_double[i + 1] <= 1.0) ||
        memcmp(&uniform_double[i + 1], &expected, sizeof(expected)) != 0) {
      fprintf(stderr,
              "double uniform mismatch at %zu: actual=%a expected=%a "
              "words=%08x/%08x\n",
              i, uniform_double[i + 1], expected,
              philox_word_reference(i * 2u, 0),
              philox_word_reference(i * 2u + 1u, 0));
      goto cleanup;
    }
  }
  CHECK_CURAND(curandSetGeneratorOffset(generator, 2));
  CHECK_CURAND(curandGenerateUniformDouble(generator, device_uniform_double, 1));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(&double_offset_value, device_uniform_double,
                        sizeof(double_offset_value), cudaMemcpyDeviceToHost));
  if (memcmp(&double_offset_value, &uniform_double[2],
             sizeof(double_offset_value)) != 0) {
    fprintf(stderr, "double-uniform 32-bit word offset mismatch\n");
    goto cleanup;
  }
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGenerateUniformDouble(generator, device_uniform_double,
                                           COUNT));
  CHECK_CURAND(curandGenerate(generator, device_words, 2));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(alternate, device_words, 2 * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < 2; ++i) {
    if (alternate[i] != philox_word_reference(2u * COUNT + i, 0)) {
      fprintf(stderr, "double-uniform stream advancement mismatch at word %zu\n",
              i);
      goto cleanup;
    }
  }

  CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(generator, 0));
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  if (curandGenerateNormal(generator, device_normal, NORMAL_COUNT - 1, 0.0f,
                           1.0f) != CURAND_STATUS_LENGTH_NOT_MULTIPLE) {
    fprintf(stderr, "odd normal output length was not rejected\n");
    goto cleanup;
  }
  if (curandGenerateNormal(generator, device_normal, 2, 0.0f, -1.0f) !=
      CURAND_STATUS_OUT_OF_RANGE) {
    fprintf(stderr, "negative normal standard deviation was not rejected\n");
    goto cleanup;
  }
  CHECK_CURAND(curandGenerateNormal(generator, device_normal, NORMAL_COUNT,
                                    0.0f, 1.0f));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(normal, device_normal, sizeof(normal),
                        cudaMemcpyDeviceToHost));
  double normal_sum = 0.0;
  for (size_t i = 0; i < NORMAL_COUNT; ++i) {
    if (!isfinite(normal[i]) || fabsf(normal[i]) > 8.0f) {
      fprintf(stderr, "normal sample is non-finite or out of bounds at %zu\n", i);
      goto cleanup;
    }
    normal_sum += normal[i];
  }
  const double normal_mean = normal_sum / NORMAL_COUNT;
  double normal_squared_error = 0.0;
  for (size_t i = 0; i < NORMAL_COUNT; ++i) {
    const double delta = normal[i] - normal_mean;
    normal_squared_error += delta * delta;
  }
  const double normal_variance = normal_squared_error / NORMAL_COUNT;
  if (fabs(normal_mean) > 0.04 || normal_variance < 0.94 ||
      normal_variance > 1.06) {
    fprintf(stderr, "normal distribution statistics out of bounds (mean %.6f, variance %.6f)\n",
            normal_mean, normal_variance);
    goto cleanup;
  }
  CHECK_CURAND(curandGenerate(generator, device_words, 2));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(alternate, device_words, 2 * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < 2; ++i) {
    if (alternate[i] != philox_word_reference(NORMAL_COUNT + i, 0)) {
      fprintf(stderr, "normal stream advancement mismatch at word %zu\n", i);
      goto cleanup;
    }
  }
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGenerateNormal(generator, device_normal, NORMAL_COUNT,
                                    0.0f, 1.0f));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(normal_repeat, device_normal, sizeof(normal_repeat),
                        cudaMemcpyDeviceToHost));
  if (memcmp(normal, normal_repeat, sizeof(normal)) != 0) {
    fprintf(stderr, "normal generation was not deterministic\n");
    goto cleanup;
  }
  CHECK_CURAND(curandSetGeneratorOffset(generator, 1));
  CHECK_CURAND(curandGenerateNormal(generator, device_normal, 2, 0.0f, 1.0f));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(normal_repeat, device_normal, 2 * sizeof(float),
                        cudaMemcpyDeviceToHost));
  if (memcmp(normal_repeat, normal + 1, 2 * sizeof(float)) != 0) {
    fprintf(stderr, "odd normal 32-bit word offset mismatch\n");
    goto cleanup;
  }
  CHECK_CURAND(curandSetGeneratorOffset(generator, 2));
  CHECK_CURAND(curandGenerateNormal(generator, device_normal, NORMAL_COUNT - 2,
                                    0.0f, 1.0f));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(normal_repeat, device_normal,
                        sizeof(normal_repeat) - 2 * sizeof(float),
                        cudaMemcpyDeviceToHost));
  if (memcmp(normal_repeat, normal + 2,
             sizeof(normal_repeat) - 2 * sizeof(float)) != 0) {
    fprintf(stderr, "normal 32-bit word offset mismatch\n");
    goto cleanup;
  }
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGenerateNormal(generator, device_normal, 2, 2.5f, 0.0f));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(normal_repeat, device_normal, 2 * sizeof(float),
                        cudaMemcpyDeviceToHost));
  if (normal_repeat[0] != 2.5f || normal_repeat[1] != 2.5f) {
    fprintf(stderr, "normal mean or zero-standard-deviation handling mismatch\n");
    goto cleanup;
  }

  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  if (curandGenerateNormalDouble(generator, device_normal_double,
                                 NORMAL_COUNT - 1, 0.0, 1.0) !=
      CURAND_STATUS_LENGTH_NOT_MULTIPLE) {
    fprintf(stderr, "odd double-normal output length was not rejected\n");
    goto cleanup;
  }
  if (curandGenerateNormalDouble(generator, device_normal_double, 2, 0.0,
                                 -1.0) != CURAND_STATUS_OUT_OF_RANGE) {
    fprintf(stderr, "negative double-normal standard deviation was not rejected\n");
    goto cleanup;
  }
  CHECK_CURAND(curandGenerateNormalDouble(generator, device_normal_double,
                                          NORMAL_COUNT, 0.0, 1.0));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(normal_double, device_normal_double,
                        sizeof(normal_double), cudaMemcpyDeviceToHost));
  double normal_double_sum = 0.0;
  for (size_t i = 0; i < NORMAL_COUNT; ++i) {
    if (!isfinite(normal_double[i]) || fabs(normal_double[i]) > 8.0) {
      fprintf(stderr,
              "double-normal sample is non-finite or out of bounds at %zu\n",
              i);
      goto cleanup;
    }
    normal_double_sum += normal_double[i];
  }
  const double normal_double_mean = normal_double_sum / NORMAL_COUNT;
  double normal_double_squared_error = 0.0;
  for (size_t i = 0; i < NORMAL_COUNT; ++i) {
    const double delta = normal_double[i] - normal_double_mean;
    normal_double_squared_error += delta * delta;
  }
  const double normal_double_variance =
      normal_double_squared_error / NORMAL_COUNT;
  if (fabs(normal_double_mean) > 0.04 || normal_double_variance < 0.94 ||
      normal_double_variance > 1.06) {
    fprintf(stderr,
            "double-normal statistics out of bounds (mean %.6f, variance %.6f)\n",
            normal_double_mean, normal_double_variance);
    goto cleanup;
  }
  CHECK_CURAND(curandGenerate(generator, device_words, 2));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(alternate, device_words, 2 * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < 2; ++i) {
    if (alternate[i] != philox_word_reference(NORMAL_COUNT + i, 0)) {
      fprintf(stderr, "double-normal stream advancement mismatch at word %zu\n",
              i);
      goto cleanup;
    }
  }
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGenerateNormalDouble(generator, device_normal_double,
                                          NORMAL_COUNT, 0.0, 1.0));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(normal_double_repeat, device_normal_double,
                        sizeof(normal_double_repeat), cudaMemcpyDeviceToHost));
  if (memcmp(normal_double, normal_double_repeat,
             sizeof(normal_double)) != 0) {
    fprintf(stderr, "double-normal generation was not deterministic\n");
    goto cleanup;
  }
  CHECK_CURAND(curandSetGeneratorOffset(generator, 1));
  CHECK_CURAND(curandGenerateNormalDouble(generator, device_normal_double, 2,
                                          0.0, 1.0));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(normal_double_repeat, device_normal_double,
                        2 * sizeof(double), cudaMemcpyDeviceToHost));
  if (memcmp(normal_double_repeat, normal_double + 1,
             2 * sizeof(double)) != 0) {
    fprintf(stderr, "double-normal odd word offset mismatch\n");
    goto cleanup;
  }
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  const double precise_mean = 0x1.3c0ca428c59fbp-3;
  CHECK_CURAND(curandGenerateNormalDouble(generator, device_normal_double, 2,
                                          precise_mean, 0.0));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(normal_double_repeat, device_normal_double,
                        2 * sizeof(double), cudaMemcpyDeviceToHost));
  if (normal_double_repeat[0] != precise_mean ||
      normal_double_repeat[1] != precise_mean) {
    fprintf(stderr, "double-normal mean or zero-deviation handling mismatch\n");
    goto cleanup;
  }

  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  if (curandGenerateLogNormal(generator, device_lognormal, NORMAL_COUNT - 1,
                              0.2f, 0.5f) !=
      CURAND_STATUS_LENGTH_NOT_MULTIPLE) {
    fprintf(stderr, "odd log-normal output length was not rejected\n");
    goto cleanup;
  }
  CHECK_CURAND(curandGenerateLogNormal(generator, device_lognormal,
                                       NORMAL_COUNT, 0.2f, 0.5f));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(lognormal, device_lognormal, sizeof(lognormal),
                        cudaMemcpyDeviceToHost));
  double lognormal_log_sum = 0.0;
  for (size_t i = 0; i < NORMAL_COUNT; ++i) {
    if (!(lognormal[i] > 0.0f) || !isfinite(lognormal[i])) {
      fprintf(stderr, "log-normal float sample is invalid at %zu\n", i);
      goto cleanup;
    }
    lognormal_log_sum += log((double)lognormal[i]);
  }
  const double lognormal_log_mean = lognormal_log_sum / NORMAL_COUNT;
  double lognormal_log_squared_error = 0.0;
  for (size_t i = 0; i < NORMAL_COUNT; ++i) {
    const double delta = log((double)lognormal[i]) - lognormal_log_mean;
    lognormal_log_squared_error += delta * delta;
  }
  const double lognormal_log_variance =
      lognormal_log_squared_error / NORMAL_COUNT;
  if (fabs(lognormal_log_mean - 0.2) > 0.04 ||
      lognormal_log_variance < 0.20 || lognormal_log_variance > 0.30) {
    fprintf(stderr,
            "log-normal float statistics out of bounds (log mean %.6f, variance %.6f)\n",
            lognormal_log_mean, lognormal_log_variance);
    goto cleanup;
  }

  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  if (curandGenerateLogNormalDouble(generator, device_lognormal_double,
                                    NORMAL_COUNT - 1, 0.2, 0.5) !=
      CURAND_STATUS_LENGTH_NOT_MULTIPLE) {
    fprintf(stderr, "odd double log-normal output length was not rejected\n");
    goto cleanup;
  }
  CHECK_CURAND(curandGenerateLogNormalDouble(generator,
                                             device_lognormal_double,
                                             NORMAL_COUNT, 0.2, 0.5));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(lognormal_double, device_lognormal_double,
                        sizeof(lognormal_double), cudaMemcpyDeviceToHost));
  double lognormal_double_log_sum = 0.0;
  for (size_t i = 0; i < NORMAL_COUNT; ++i) {
    if (!(lognormal_double[i] > 0.0) || !isfinite(lognormal_double[i])) {
      fprintf(stderr, "double log-normal sample is invalid at %zu\n", i);
      goto cleanup;
    }
    lognormal_double_log_sum += log(lognormal_double[i]);
  }
  const double lognormal_double_log_mean =
      lognormal_double_log_sum / NORMAL_COUNT;
  double lognormal_double_log_squared_error = 0.0;
  for (size_t i = 0; i < NORMAL_COUNT; ++i) {
    const double delta = log(lognormal_double[i]) - lognormal_double_log_mean;
    lognormal_double_log_squared_error += delta * delta;
  }
  const double lognormal_double_log_variance =
      lognormal_double_log_squared_error / NORMAL_COUNT;
  if (fabs(lognormal_double_log_mean - 0.2) > 0.04 ||
      lognormal_double_log_variance < 0.20 ||
      lognormal_double_log_variance > 0.30) {
    fprintf(stderr,
            "double log-normal statistics out of bounds (log mean %.6f, variance %.6f)\n",
            lognormal_double_log_mean, lognormal_double_log_variance);
    goto cleanup;
  }
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGenerateLogNormalDouble(generator,
                                             device_lognormal_double,
                                             NORMAL_COUNT, 0.2, 0.5));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(lognormal_double_repeat, device_lognormal_double,
                        sizeof(lognormal_double_repeat),
                        cudaMemcpyDeviceToHost));
  if (memcmp(lognormal_double, lognormal_double_repeat,
             sizeof(lognormal_double)) != 0) {
    fprintf(stderr, "double log-normal generation was not deterministic\n");
    goto cleanup;
  }
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGenerateLogNormalDouble(generator,
                                             device_lognormal_double, 2,
                                             log(2.5), 0.0));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(lognormal_double_repeat, device_lognormal_double,
                        2 * sizeof(double), cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < 2; ++i) {
    const double error = lognormal_double_repeat[i] - 2.5;
    if (fabs(error) > 1.0e-14) {
      fprintf(stderr,
              "double log-normal transform mismatch at %zu: got %.17g (%a), "
              "expected 2.5 (error %.3g)\n",
              i, lognormal_double_repeat[i], lognormal_double_repeat[i], error);
      goto cleanup;
    }
  }

  CHECK_CURAND(curandSetGeneratorOffset(generator, OFFSET));
  CHECK_CURAND(curandGenerate(generator, device_words + 1, COUNT));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(alternate, device_words + 1, sizeof(alternate),
                        cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < COUNT; ++i) {
    if (alternate[i] != guarded[i + 1 + OFFSET]) {
      fprintf(stderr, "absolute output-word offset mismatch at output %zu\n", i);
      goto cleanup;
    }
  }

  CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(generator,
                                                  UINT64_C(0x123456789abcdef0)));
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGenerate(generator, device_words + 1, BASE_COUNT));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(alternate, device_words + 1, sizeof(alternate),
                        cudaMemcpyDeviceToHost));
  if (memcmp(alternate, &guarded[1], sizeof(alternate)) == 0) {
    fprintf(stderr, "changing the seed did not change the generated sequence\n");
    goto cleanup;
  }

  CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(generator, 0));
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGenerateUniform(generator, device_uniform, COUNT));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(uniform, device_uniform, sizeof(uniform),
                        cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < COUNT; ++i) {
    const float expected =
        ((float)(guarded[i + 1] >> 8) + 1.0f) * 0x1.0p-24f;
    if (!(uniform[i] > 0.0f && uniform[i] <= 1.0f) ||
        memcmp(&uniform[i], &expected, sizeof(expected)) != 0) {
      fprintf(stderr, "uniform conversion mismatch at output %zu\n", i);
      goto cleanup;
    }
  }

  CHECK_CUDA(cudaStreamCreate(&stream));
  CHECK_CURAND(curandSetStream(generator, stream));
  CHECK_CURAND(curandSetPseudoRandomGeneratorSeed(generator, 0));
  CHECK_CURAND(curandSetGeneratorOffset(generator, 0));
  CHECK_CURAND(curandGenerate(generator, device_words + 1, BASE_COUNT));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  CHECK_CUDA(cudaMemcpy(alternate, device_words + 1, sizeof(alternate),
                        cudaMemcpyDeviceToHost));
  if (memcmp(alternate, &guarded[1], sizeof(alternate)) != 0) {
    fprintf(stderr, "stream launch was not reproducible\n");
    goto cleanup;
  }

  puts("PASS: RTX 3080 Philox known-answer, seed, offsets, uniform float/double,");
  puts("      normal/log-normal float/double, stream, and guards");
  puts("NOTE: deterministic local mapping passed; NVIDIA cuRAND bitwise parity is unverified");
  exit_code = 0;

cleanup:
  if (generator) {
    if (stream)
      (void)curandSetStream(generator, NULL);
    (void)curandDestroyGenerator(generator);
  }
  if (stream)
    (void)cudaStreamDestroy(stream);
  if (device_uniform)
    (void)cudaFree(device_uniform);
  if (device_uniform_double)
    (void)cudaFree(device_uniform_double);
  if (device_normal)
    (void)cudaFree(device_normal);
  if (device_normal_double)
    (void)cudaFree(device_normal_double);
  if (device_lognormal)
    (void)cudaFree(device_lognormal);
  if (device_lognormal_double)
    (void)cudaFree(device_lognormal_double);
  if (device_words)
    (void)cudaFree(device_words);
  return exit_code;
}
