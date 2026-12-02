#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../../.." && pwd -P)
BUILD_DIR=${BUILD_DIR:-"$REPO_ROOT/cuda/build"}
NVJITLINK=${NVJITLINK:-"$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12"}
CLANG=${CLANG:-"$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin/clang"}
LLC=${LLC:-"$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin/llc"}
PTX_OUTPUT=${PTX_OUTPUT:-"$SCRIPT_DIR/strsm_batched.ptx"}
CUBIN_OUTPUT=${CUBIN_OUTPUT:-"$SCRIPT_DIR/strsm_batched.sm_86.cubin"}

CLANG="$CLANG" LLC="$LLC" "$SCRIPT_DIR/build_strsm_ptx.sh" "$PTX_OUTPUT"
"$SCRIPT_DIR/build_strsm_cubin.sh" \
    "$BUILD_DIR/ptxjit" "$NVJITLINK" "$CUBIN_OUTPUT" "$PTX_OUTPUT"
