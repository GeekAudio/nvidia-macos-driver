#!/bin/sh
set -eu
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
: "${PTXJIT:?set PTXJIT to the SDK ptxjit executable}"
: "${NVJITLINK:?set NVJITLINK to libnvJitLink.so.12}"
output_dir=${1:-$script_dir}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nvk-batchnorm.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
case ${2:-inference} in
  inference) base=batchnorm_inference_f32; size=128 ;;
  training) base=batchnorm_training_f32; size=280; entry_suffix=_v4 ;;
  graph) base=batchnorm_graph_f32; size=128 ;;
  *) echo "expected inference, training or graph" >&2; exit 2 ;;
esac
"${CLANG:-clang}" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
  '-D__global__=__attribute__((global))' -include __clang_cuda_builtin_vars.h \
  -I "$script_dir" -O2 -ffp-contract=off -S -emit-llvm "$script_dir/$base.cu" -o "$tmp/device.ll"
"${LLC:-llc}" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 "$tmp/device.ll" -o "$tmp/$base.ptx"
"$PTXJIT" "$NVJITLINK" "$tmp/$base.ptx" "$tmp/$base.sm_86.cubin"
python3 "$script_dir/../cublaslt/verify_cubin.py" --entry "nvk_cudnn_$base${entry_suffix:-}" \
  --parameter-size "$size" --ptx "$tmp/$base.ptx" --cubin "$tmp/$base.sm_86.cubin"
if [ "$base" = batchnorm_inference_f32 ]; then
  for entry in nvk_cudnn_batchnorm_inference_f16_v1 nvk_cudnn_batchnorm_inference_bf16_v1; do
    python3 "$script_dir/../cublaslt/verify_cubin.py" \
      --entry "$entry" --parameter-size "$size" \
      --ptx "$tmp/$base.ptx" --cubin "$tmp/$base.sm_86.cubin"
  done
  for entry in nvk_cudnn_batchnorm_inference_f32_v2 \
              nvk_cudnn_batchnorm_inference_f16_v2 \
              nvk_cudnn_batchnorm_inference_bf16_v2; do
    python3 "$script_dir/../cublaslt/verify_cubin.py" \
      --entry "$entry" --parameter-size 144 \
      --ptx "$tmp/$base.ptx" --cubin "$tmp/$base.sm_86.cubin"
  done
fi
if [ "$base" = batchnorm_training_f32 ]; then
  for entry in nvk_cudnn_batchnorm_training_f16_v1 nvk_cudnn_batchnorm_training_bf16_v1; do
    python3 "$script_dir/../cublaslt/verify_cubin.py" \
      --entry "$entry" --parameter-size "$size" \
      --ptx "$tmp/$base.ptx" --cubin "$tmp/$base.sm_86.cubin"
  done
fi
mkdir -p "$output_dir"
cp "$tmp/$base.ptx" "$tmp/$base.sm_86.cubin" "$output_dir/"
