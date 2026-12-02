// Correctness-first general GEMM for libtinycublas' residual F16/F32 path (ggml only reaches cuBLAS for unquantized GEMMs,
// mostly prompt-time). One kernel, all dtype/transpose cases; a tensor-core version comes later (perf is prompt-only).
// C[m,n] = alpha * op(A)[m,k] * op(B)[k,n] + beta * C, column-major (cuBLAS convention). in AND out dtype each f32/f16/bf16;
// compute is always f32. ggml calls this with Ctype=CUDA_R_16F for f16 matmuls, so writing f32 there overruns a half-sized dst.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
extern "C" __global__ void tinyblas_gemm_f32(
    const void* A, const void* B, void* C, int m, int n, int k,
    int lda, int ldb, int ldc, float alpha, float beta,
    int opA, int opB, int in_dtype, int out_dtype) {   // opA/opB: 0=N,1=T ; dtypes: 0=f32,1=f16,2=bf16
  int col = blockIdx.y * blockDim.y + threadIdx.y;   // n
  int row = blockIdx.x * blockDim.x + threadIdx.x;   // m
  if (row >= m || col >= n) return;
  float acc = 0.f;
  for (int e = 0; e < k; e++) {
    int ai = (opA==0) ? (row + (long)e*lda) : (e + (long)row*lda);   // col-major op(A)
    int bi = (opB==0) ? (e + (long)col*ldb) : (col + (long)e*ldb);
    float a, b;
    if (in_dtype==0) { a=((const float*)A)[ai]; b=((const float*)B)[bi]; }
    else if (in_dtype==1) { a=__half2float(((const __half*)A)[ai]); b=__half2float(((const __half*)B)[bi]); }
    else { a=__bfloat162float(((const __nv_bfloat16*)A)[ai]); b=__bfloat162float(((const __nv_bfloat16*)B)[bi]); }
    acc += a*b;
  }
  long ci = row + (long)col*ldc;
  float prev = 0.f;
  if (beta != 0.f) {
    if (out_dtype==0) prev=((const float*)C)[ci];
    else if (out_dtype==1) prev=__half2float(((const __half*)C)[ci]);
    else prev=__bfloat162float(((const __nv_bfloat16*)C)[ci]);
  }
  float outv = alpha*acc + beta*prev;
  if (out_dtype==0) ((float*)C)[ci]=outv;
  else if (out_dtype==1) ((__half*)C)[ci]=__float2half(outv);
  else ((__nv_bfloat16*)C)[ci]=__float2bfloat16(outv);
}
