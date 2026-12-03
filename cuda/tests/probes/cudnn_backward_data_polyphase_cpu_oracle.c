/*
 * Host-only oracle for the mathematical polyphase decomposition of
 * convolution backward-data.
 *
 * This validates one explicit transform model for stride > 1, symmetric
 * convolution padding, unit dilation, NCHW, and cross-correlation. For each
 * dimension, write input_index + pad = folded_index * stride + residue. Split
 * filter taps by that same residue, so the identity is
 *
 *   dx[..., u*S+q] = sum_{k,t: t*S+q < R}
 *                      dy[..., u-t] * W[..., t*S+q].
 *
 * Spatial residues move into output channels, and the resulting folded
 * convolution has stride one. The folded output can contain tail cells that
 * the final unfold discards when the original input size is not
 * stride-aligned.
 *
 * This is deliberately not an implementation of cuDNN's opaque descriptor
 * generation or tensor-transform ABI. cuDNN documents the purpose and fields
 * of those descriptors, but not their complete index mapping. This oracle
 * therefore must not be used as evidence that an observed NVIDIA descriptor
 * set follows this particular layout.
 *
 * Build: cc -std=c11 -O2 -Wall -Wextra -Werror
 *          cudnn_backward_data_polyphase_cpu_oracle.c -lm -o /tmp/polyphase
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  int n, c, k, h, w;
  int r, s;
  int stride_h, stride_w;
  int pad_h, pad_w;
  int diff_h, diff_w;
  int taps_h, taps_w;
  int folded_h, folded_w;
} Problem;

static size_t off4(int a, int b, int c, int d, int B, int C, int D) {
  return (((size_t)a * (size_t)B + (size_t)b) * (size_t)C + (size_t)c) *
             (size_t)D +
         (size_t)d;
}

static void direct_backward_data(const Problem *p, const float *filter,
                                 const float *diff, float *grad) {
  for (int n = 0; n < p->n; ++n)
    for (int c = 0; c < p->c; ++c)
      for (int ih = 0; ih < p->h; ++ih)
        for (int iw = 0; iw < p->w; ++iw) {
          float sum = 0.0f;
          for (int k = 0; k < p->k; ++k)
            for (int r = 0; r < p->r; ++r) {
              const int h_num = ih + p->pad_h - r;
              if (h_num < 0 || h_num % p->stride_h != 0)
                continue;
              const int oh = h_num / p->stride_h;
              if (oh >= p->diff_h)
                continue;
              for (int s = 0; s < p->s; ++s) {
                const int w_num = iw + p->pad_w - s;
                if (w_num < 0 || w_num % p->stride_w != 0)
                  continue;
                const int ow = w_num / p->stride_w;
                if (ow >= p->diff_w)
                  continue;
                sum += filter[off4(k, c, r, s, p->c, p->r, p->s)] *
                       diff[off4(n, k, oh, ow, p->k, p->diff_h,
                                 p->diff_w)];
              }
            }
          grad[off4(n, c, ih, iw, p->c, p->h, p->w)] = sum;
        }
}

static int polyphase_backward_data(const Problem *p, const float *filter,
                                   const float *diff, float *grad) {
  const int phases = p->stride_h * p->stride_w;
  const size_t folded_filter_count =
      (size_t)p->k * (size_t)(p->c * phases) * (size_t)p->taps_h *
      (size_t)p->taps_w;
  const size_t folded_grad_count =
      (size_t)p->n * (size_t)(p->c * phases) * (size_t)p->folded_h *
      (size_t)p->folded_w;
  float *folded_filter = (float *)calloc(folded_filter_count, sizeof(float));
  float *folded_grad = (float *)calloc(folded_grad_count, sizeof(float));
  if (!folded_filter || !folded_grad) {
    free(folded_filter);
    free(folded_grad);
    return 0;
  }

  /* Filter-fold: (k,c,r,s) -> (k,c*Sh*Sw + rh*Sw + rw,r/Sh,s/Sw). */
  for (int k = 0; k < p->k; ++k)
    for (int c = 0; c < p->c; ++c)
      for (int r = 0; r < p->r; ++r)
        for (int s = 0; s < p->s; ++s) {
          const int rh = r % p->stride_h;
          const int rw = s % p->stride_w;
          const int th = r / p->stride_h;
          const int tw = s / p->stride_w;
          const int folded_c = c * phases + rh * p->stride_w + rw;
          folded_filter[off4(k, folded_c, th, tw, p->c * phases,
                             p->taps_h, p->taps_w)] =
              filter[off4(k, c, r, s, p->c, p->r, p->s)];
        }

  /* Unit-stride backward-data on each residue channel. */
  for (int n = 0; n < p->n; ++n)
    for (int c = 0; c < p->c; ++c)
      for (int rh = 0; rh < p->stride_h; ++rh)
        for (int rw = 0; rw < p->stride_w; ++rw) {
          const int folded_c = c * phases + rh * p->stride_w + rw;
          for (int ih = 0; ih < p->folded_h; ++ih)
            for (int iw = 0; iw < p->folded_w; ++iw) {
              float sum = 0.0f;
              for (int k = 0; k < p->k; ++k)
                for (int th = 0; th < p->taps_h; ++th) {
                  const int oh = ih - th;
                  if (oh < 0 || oh >= p->diff_h)
                    continue;
                  for (int tw = 0; tw < p->taps_w; ++tw) {
                    const int ow = iw - tw;
                    if (ow < 0 || ow >= p->diff_w)
                      continue;
                    sum += folded_filter[off4(k, folded_c, th, tw,
                                               p->c * phases, p->taps_h,
                                               p->taps_w)] *
                           diff[off4(n, k, oh, ow, p->k, p->diff_h,
                                     p->diff_w)];
                  }
                }
              folded_grad[off4(n, folded_c, ih, iw, p->c * phases,
                               p->folded_h, p->folded_w)] = sum;
            }
        }

  /* Grad-unfold: crop the padded input border and any stride-alignment tail. */
  for (int n = 0; n < p->n; ++n)
    for (int c = 0; c < p->c; ++c)
      for (int ih = 0; ih < p->h; ++ih)
        for (int iw = 0; iw < p->w; ++iw) {
          const int extended_h = ih + p->pad_h;
          const int extended_w = iw + p->pad_w;
          const int rh = extended_h % p->stride_h;
          const int rw = extended_w % p->stride_w;
          const int folded_c = c * phases + rh * p->stride_w + rw;
          grad[off4(n, c, ih, iw, p->c, p->h, p->w)] =
              folded_grad[off4(n, folded_c, extended_h / p->stride_h,
                               extended_w / p->stride_w, p->c * phases,
                               p->folded_h, p->folded_w)];
        }

  free(folded_filter);
  free(folded_grad);
  return 1;
}

static int run_case(Problem p, unsigned seed) {
  p.diff_h = (p.h + 2 * p.pad_h - p.r) / p.stride_h + 1;
  p.diff_w = (p.w + 2 * p.pad_w - p.s) / p.stride_w + 1;
  p.taps_h = (p.r + p.stride_h - 1) / p.stride_h;
  p.taps_w = (p.s + p.stride_w - 1) / p.stride_w;
  p.folded_h = (p.h + 2 * p.pad_h + p.stride_h - 1) / p.stride_h;
  p.folded_w = (p.w + 2 * p.pad_w + p.stride_w - 1) / p.stride_w;

  const size_t filter_count =
      (size_t)p.k * (size_t)p.c * (size_t)p.r * (size_t)p.s;
  const size_t diff_count =
      (size_t)p.n * (size_t)p.k * (size_t)p.diff_h * (size_t)p.diff_w;
  const size_t grad_count =
      (size_t)p.n * (size_t)p.c * (size_t)p.h * (size_t)p.w;
  float *filter = (float *)calloc(filter_count, sizeof(float));
  float *diff = (float *)calloc(diff_count, sizeof(float));
  float *direct = (float *)calloc(grad_count, sizeof(float));
  float *folded = (float *)calloc(grad_count, sizeof(float));
  if (!filter || !diff || !direct || !folded) {
    free(filter);
    free(diff);
    free(direct);
    free(folded);
    return 0;
  }

  for (size_t i = 0; i < filter_count; ++i) {
    seed = seed * 1664525u + 1013904223u;
    filter[i] = ((int)((seed >> 8) % 2001u) - 1000) * (1.0f / 1000.0f);
  }
  for (size_t i = 0; i < diff_count; ++i) {
    seed = seed * 1664525u + 1013904223u;
    diff[i] = ((int)((seed >> 8) % 2001u) - 1000) * (1.0f / 1000.0f);
  }

  direct_backward_data(&p, filter, diff, direct);
  if (!polyphase_backward_data(&p, filter, diff, folded)) {
    free(filter);
    free(diff);
    free(direct);
    free(folded);
    return 0;
  }

  float max_abs = 0.0f;
  size_t mismatches = 0;
  for (size_t i = 0; i < grad_count; ++i) {
    const float error = fabsf(direct[i] - folded[i]);
    if (error > max_abs)
      max_abs = error;
    if (error > 2.0e-6f * fmaxf(1.0f, fabsf(direct[i])))
      ++mismatches;
  }
  printf("N=%d C=%d K=%d HxW=%dx%d RxS=%dx%d stride=%dx%d diff=%dx%d "
         "folded=%dx%d maxAbs=%g mismatches=%zu/%zu\n",
         p.n, p.c, p.k, p.h, p.w, p.r, p.s, p.stride_h, p.stride_w,
         p.diff_h, p.diff_w, p.folded_h, p.folded_w, (double)max_abs,
         mismatches, grad_count);

  free(filter);
  free(diff);
  free(direct);
  free(folded);
  return mismatches == 0;
}

int main(void) {
  const Problem cases[] = {
      {.n = 1, .c = 2, .k = 3, .h = 9, .w = 11, .r = 3, .s = 3,
       .stride_h = 2, .stride_w = 3, .pad_h = 1, .pad_w = 1},
      {.n = 2, .c = 3, .k = 2, .h = 10, .w = 14, .r = 4, .s = 5,
       .stride_h = 2, .stride_w = 3, .pad_h = 0, .pad_w = 0},
      {.n = 1, .c = 1, .k = 4, .h = 7, .w = 8, .r = 4, .s = 2,
       .stride_h = 3, .stride_w = 2, .pad_h = 1, .pad_w = 2},
      {.n = 1, .c = 2, .k = 2, .h = 8, .w = 9, .r = 1, .s = 1,
       .stride_h = 3, .stride_w = 2},
  };
  int passed = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
    passed += run_case(cases[i], (unsigned)(0x51f15e5du + i));
  printf("%s: %d/%zu cases\n",
         passed == (int)(sizeof(cases) / sizeof(cases[0])) ? "PASS" : "FAIL",
         passed, sizeof(cases) / sizeof(cases[0]));
  return passed == (int)(sizeof(cases) / sizeof(cases[0])) ? 0 : 1;
}
