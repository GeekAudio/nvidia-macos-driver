#!/bin/bash
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }
valid_version() { [[ $1 =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; }

root=${HACKINTOSH_CUDA_INFERENCE_HOME:-"$HOME/Library/Application Support/GeekAudio/Hackintosh-cuda-Inference"}
[[ $root == /* ]] || fail 'Use an absolute installation directory.'
mode=${1:-install}
case "$mode" in
    install|--check) [[ $# -le 1 || ( $mode == install && $# == 2 ) ]] || fail 'Unexpected arguments.' ;;
    --rollback) [[ $# == 2 ]] && valid_version "$2" || fail 'Usage: install.sh --rollback vX.Y.Z' ;;
    --help)
        printf '%s\n' 'Usage: install.sh [install [extracted-directory] | --check | --rollback vX.Y.Z]'
        exit 0 ;;
    *) fail 'Run install.sh --help for usage.' ;;
esac
[[ $(uname -s) == Darwin && $(uname -m) == x86_64 &&
   $(/usr/sbin/sysctl -in sysctl.proc_translated 2>/dev/null || true) != 1 ]] ||
    fail 'This package requires an Intel Mac running macOS.'

verify_files() (
    cd "$1"
    grep -qxF 'profile=local-llm-inference' VERSION
    if [[ -d targets ]]; then
        grep -qxF 'layout=multi-sm-v1' VERSION
    else
        grep -qxF 'target=sm_86' VERSION
    fi
    /usr/bin/shasum -a 256 -c SHA256SUMS >/dev/null
    while IFS=$'\t' read -r path target; do
        [[ $(readlink "$path") == "$target" && -f $path ]]
    done < SYMLINKS
    shopt -s nullglob
    binaries=(bin/llama-completion bin/*.dylib bin/*.so)
    if [[ -d targets ]]; then
        binaries+=(targets/*/bin/vector_add targets/*/bin/*.dylib targets/*/bin/*.so
            targets/*/renderer/libvulkan_nouveau.dylib)
    else
        binaries+=(bin/vector_add renderer/libvulkan_nouveau.dylib)
    fi
    for binary in "${binaries[@]}"; do
        [[ -L $binary ]] || /usr/bin/codesign --verify --strict "$binary"
    done
)

verify_gpu() (
    cd /
    devices=$("$1/llama-infer" --list-devices 2>&1) || fail "$devices"
    unset CUDA_VK_ICD_LIBRARY DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH DYLD_INSERT_LIBRARIES
    if [[ -d $1/targets ]]; then
        printf '%s\n' "$devices" | grep -E '^[[:space:]]*CUDA0: NVIDIA ' ||
            fail 'CUDA0 was not available with the selected NVK renderer.'
        source "$1/select-target.sh"
        select_inference_target "$1"
        printf 'Selected CUDA target %s\n' "$INFERENCE_SM"
        CUDA_VK_ICD_LIBRARY="$INFERENCE_RENDERER" "$INFERENCE_PROFILE/bin/vector_add" \
            "$INFERENCE_PROFILE/cuda/kernels/vector_add.$INFERENCE_SM.cubin"
    else
        printf '%s\n' "$devices" | grep -E '^[[:space:]]*CUDA0: NVIDIA GeForce RTX 3080 \(.*\) \(10240 MiB,' ||
            fail 'CUDA0 must be an RTX 3080 10 GB with a working NVK driver for this release.'
        "$1/bin/vector_add" "$1/cuda/kernels/vector_add.sm_86.cubin"
    fi
)

if [[ $mode == --check ]]; then
    verify_files "$root/current"
    verify_gpu "$root/current"
    exit 0
fi

mkdir -p "$root"
lock="$root/.install-lock"
mkdir "$lock" || fail 'Another installation holds the lock.'
stage=''
pending="$lock/current"
trap 'if [[ -n $stage ]]; then rm -rf -- "$stage"; fi; rm -f -- "$pending"; rmdir -- "$lock"' EXIT
if [[ -e $root/current || -L $root/current ]]; then
    [[ -L $root/current ]] && valid_version "$(readlink "$root/current")" ||
        fail 'The existing current path is not a managed version link.'
fi

if [[ $mode == install ]]; then
    source_dir=$(cd "${2:-$(dirname "$0")}" && pwd -P)
    version=$(sed -n 's/^version=//p' "$source_dir/VERSION")
    valid_version "$version" || fail 'Invalid inference package version.'
    verify_files "$source_dir"
    destination="$root/$version"
    if [[ -e $destination || -L $destination ]]; then
        [[ -d $destination && ! -L $destination ]] || fail 'Unexpected version path.'
        cmp -s "$source_dir/SHA256SUMS" "$destination/SHA256SUMS" ||
            fail 'This version already exists with different files.'
        verify_files "$destination"
    else
        stage=$(mktemp -d "$root/.stage.XXXXXXXX")
        /bin/cp -Rp "$source_dir/." "$stage/"
        verify_files "$stage"
        verify_gpu "$stage"
        /bin/mv "$stage" "$destination"
        stage=''
    fi
else
    version=$2
    destination="$root/$version"
    [[ -d $destination && ! -L $destination ]] || fail 'That release is not installed.'
    verify_files "$destination"
fi

verify_gpu "$destination"
ln -s "$version" "$pending"
/bin/mv -hf "$pending" "$root/current"
printf 'Active inference release %s\nRun: "%s/current/llama-infer" --list-devices\n' "$version" "$root"
