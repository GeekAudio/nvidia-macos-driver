#include "curand.h"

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
  puts("PASS: CPU Philox4x32-10 zero-counter known-answer vector");
  return 0;
}

int main(int argc, char **argv) {
  if (argc == 2 && strcmp(argv[1], "--reference-only") == 0)
    return run_reference_vector();
  if (argc != 1) {
    fprintf(stderr, "usage: %s [--reference-only]\n", argv[0]);
    return 2;
  }
  enum { COUNT = 64, OFFSET = 7, BASE_COUNT = COUNT + OFFSET };
  const uint32_t canary_before = UINT32_C(0xa55a5aa5);
  const uint32_t canary_after = UINT32_C(0x5aa5a55a);
  const uint32_t expected_zero_seed[4] = {
      UINT32_C(0x6627e8d5), UINT32_C(0xe169c58d),
      UINT32_C(0xbc57ac4c), UINT32_C(0x9b00dbd8)};
  curandGenerator_t generator = NULL;
  cudaStream_t stream = NULL;
  unsigned int *device_words = NULL;
  float *device_uniform = NULL;
  uint32_t guarded[BASE_COUNT + 2];
  uint32_t alternate[COUNT];
  float uniform[COUNT];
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

  puts("PASS: RTX 3080 Philox known-answer, seed, offset, uniform, stream, and guards");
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
  if (device_words)
    (void)cudaFree(device_words);
  return exit_code;
}
