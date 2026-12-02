#ifndef NVK_CUBLASLT_OVERLAP_H
#define NVK_CUBLASLT_OVERLAP_H

#include <stdbool.h>
#include <stdint.h>

__extension__ typedef unsigned __int128 nvk_cublaslt_overlap_u128;

/* Sum floor((a*i+b)/modulus), i in [0,n), in logarithmic time. */
static nvk_cublaslt_overlap_u128
nvk_cublaslt_overlap_floor_sum(uint64_t n, uint64_t modulus, uint64_t a,
                              uint64_t b)
{
  nvk_cublaslt_overlap_u128 answer = 0;
  if (n == 0 || modulus == 0)
    return 0;

  for (;;) {
    if (a >= modulus) {
      answer += (nvk_cublaslt_overlap_u128)(n - 1) * n * (a / modulus) / 2;
      a %= modulus;
    }
    if (b >= modulus) {
      answer += (nvk_cublaslt_overlap_u128)n * (b / modulus);
      b %= modulus;
    }

    nvk_cublaslt_overlap_u128 y_max =
        (nvk_cublaslt_overlap_u128)a * n + b;
    if (y_max < modulus)
      return answer;

    n = (uint64_t)(y_max / modulus);
    b = (uint64_t)(y_max % modulus);
    uint64_t old_modulus = modulus;
    modulus = a;
    a = old_modulus;
  }
}

static uint64_t
nvk_cublaslt_overlap_residue_count_less(uint64_t n, uint64_t modulus,
                                        uint64_t multiplier, uint64_t limit)
{
  if (limit == 0)
    return 0;
  if (limit >= modulus)
    return n;

  nvk_cublaslt_overlap_u128 base =
      nvk_cublaslt_overlap_floor_sum(n, modulus, multiplier, 0);
  nvk_cublaslt_overlap_u128 shifted = nvk_cublaslt_overlap_floor_sum(
      n, modulus, multiplier, modulus - limit);
  uint64_t count_at_least_limit = (uint64_t)(shifted - base);
  return n - count_at_least_limit;
}

static uint64_t
nvk_cublaslt_overlap_gcd(uint64_t a, uint64_t b)
{
  while (b != 0) {
    uint64_t remainder = a % b;
    a = b;
    b = remainder;
  }
  return a;
}

/* Check whether any two batches address the same output element. In a
 * matrix with active row width `inner` and leading dimension `ld`, a
 * positive batch displacement overlaps exactly when its residue modulo
 * `ld` is within inner-1 elements of either row boundary. Counting those
 * residues with floor sums keeps this bounded by O(log(ld)) even for huge
 * batch counts, while preserving non-overlapping interleaves in padding. */
static bool
nvk_cublaslt_output_batches_overlap_geometry(uint64_t inner, uint64_t outer,
                                             uint64_t ld,
                                             uint64_t batch_stride,
                                             uint32_t batch_count)
{
  if (batch_count <= 1)
    return false;
  if (inner == 0 || outer == 0 || ld < inner || batch_stride == 0)
    return true;

  nvk_cublaslt_overlap_u128 span_wide =
      (nvk_cublaslt_overlap_u128)(outer - 1) * ld + inner;
  if (span_wide > UINT64_MAX)
    return true;
  uint64_t matrix_span = (uint64_t)span_wide;
  uint64_t max_distance = (matrix_span - 1) / batch_stride;
  if (max_distance > (uint64_t)batch_count - 1)
    max_distance = (uint64_t)batch_count - 1;
  if (max_distance == 0)
    return false;

  uint64_t common = nvk_cublaslt_overlap_gcd(batch_stride, ld);
  uint64_t modulus = ld / common;
  if (modulus == 1)
    return true;

  uint64_t multiplier = (batch_stride / common) % modulus;
  uint64_t boundary_width = (inner - 1) / common;
  uint64_t n = max_distance + 1; /* Include q=0, then remove it below. */
  uint64_t low_count = nvk_cublaslt_overlap_residue_count_less(
      n, modulus, multiplier, boundary_width + 1);
  uint64_t high_count =
      n - nvk_cublaslt_overlap_residue_count_less(
              n, modulus, multiplier, modulus - boundary_width);

  /* q=0 is always in the low interval but is not a batch pair. */
  return low_count > 1 || high_count != 0;
}

#endif /* NVK_CUBLASLT_OVERLAP_H */
