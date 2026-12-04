#!/bin/bash
set -euo pipefail

[[ $# == 4 || $# == 5 ]] || {
    printf '%s\n' 'Usage: package.sh <validated-sdk> <validated-llama> <vX.Y.Z> <output-directory> [sm_120-stage]' >&2
    exit 1
}
sdk=$(cd "$1" && pwd -P)
llama=$(cd "$2" && pwd -P)
blackwell=''
if [[ $# == 5 ]]; then
    blackwell=$(cd "$5" && pwd -P)
fi
version=$3
[[ $version =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]
mkdir -p "$4"
out=$(cd "$4" && pwd -P)
scripts=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$scripts/../.." && pwd -P)
package="Hackintosh-cuda-$version"
archive="$package.zip"
[[ ! -e $out/$archive ]]

export COPYFILE_DISABLE=1
(cd "$sdk" && grep -qxF 'sdk_inputs=clean' VERSION &&
    grep -qxF 'target_gpu=RTX 3080 sm_86' VERSION && shasum -a 256 -c SHA256SUMS >/dev/null)
(cd "$llama" && grep -qxF 'cuda_graphs=enabled' VERSION && shasum -a 256 -c SHA256SUMS >/dev/null)
source_line=$(grep '^source_commit=' "$sdk/VERSION")
if [[ -n $blackwell ]]; then
    (cd "$blackwell" && grep -qxF 'target=sm_120' VERSION &&
        grep -qxF "$source_line" VERSION &&
        grep -qxF 'llama_tools_commit=08dc1cea' VERSION &&
        grep -qxF 'cuda_graphs=enabled' VERSION && shasum -a 256 -c SHA256SUMS >/dev/null)
    grep -qxF 'llama_tools_commit=08dc1cea' "$llama/VERSION"
fi
stage=$(mktemp -d "$out/.inference-stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
payload="$stage/$package"
mkdir -p "$payload/bin" "$payload/cuda/kernels/"{macuda,cublaslt}
mkdir -p "$payload/tools"

for name in libcuda libcudart libcublas libcublasLt; do
    cp -p "$sdk/bin/${name}_nvk.dylib" "$payload/bin/"
    ln -s "${name}_nvk.dylib" "$payload/bin/$name.dylib"
done
# Keep the actual GGML plugin and the versioned links used by the completion binary.
(
    cd "$llama/bin"
    cp -Pp llama-completion libllama-completion-impl.dylib libggml-cuda.dylib \
        libggml-cuda.so libggml-cpu.so libggml{,-base}.*dylib libllama{,-common}.*dylib "$payload/bin/"
)
cp -p "$sdk/bin/vector_add" "$payload/bin/"
cp -p "$sdk/cuda/kernels/vector_add.sm_86.cubin" "$payload/cuda/kernels/"
cp -p "$sdk/cuda/kernels/macuda/gemm.sm_86.cubin" "$payload/cuda/kernels/macuda/"
cp -p "$sdk/cuda/kernels/cublaslt/"*.cubin "$payload/cuda/kernels/cublaslt/"
cp -Rp "$sdk/renderer" "$sdk/licenses" "$payload/"
rm -rf -- "$payload/renderer/tests"
cp -p "$sdk/LICENSE" "$llama/LICENSE.llama.cpp" "$payload/"
cp -p "$repo/NOTICE" "$payload/"
cp -p "$scripts/"{install.sh,llama-infer,README.md} "$payload/"
cp -p "$repo/cuda/extract-cubin.py" "$payload/tools/"
chmod 755 "$payload/"{install.sh,llama-infer}

if [[ -n $blackwell ]]; then
    ampere="$payload/targets/sm_86"
    blackwell_profile="$payload/targets/sm_120"
    mkdir -p "$ampere/bin" "$blackwell_profile/bin"
    mv "$payload/bin/"libcuda*.dylib "$payload/bin/"libcublas*.dylib \
        "$payload/bin"/libggml-cuda.{dylib,so} "$payload/bin/vector_add" "$ampere/bin/"
    mv "$payload/cuda" "$payload/renderer" "$ampere/"
    grep -E '^(source_commit|renderer_source_revision|renderer_sha256)=' "$sdk/VERSION" > "$ampere/VERSION"
    printf 'target=sm_86\n' >> "$ampere/VERSION"
    printf 'bundled\n' > "$ampere/renderer-policy"

    cp -p "$blackwell/bin/"{libcuda_nvk,libcudart_nvk,libcublas_nvk,libcublasLt_nvk,libggml-cuda}.dylib \
        "$blackwell/bin/vector_add" "$blackwell_profile/bin/"
    cp -p "$blackwell/VERSION" "$blackwell_profile/VERSION"
    cp -Rp "$blackwell/cuda" "$blackwell_profile/"
    for name in libcuda libcudart libcublas libcublasLt; do
        ln -s "${name}_nvk.dylib" "$blackwell_profile/bin/$name.dylib"
    done
    ln -s libggml-cuda.dylib "$blackwell_profile/bin/libggml-cuda.so"
    printf 'system\n' > "$blackwell_profile/renderer-policy"
    cp -p "$scripts/select-target.sh" "$payload/"
    for sm in sm_86 sm_120; do
        profile="$payload/targets/$sm"
        for image in "$profile/cuda/kernels/vector_add.$sm.cubin" \
            "$profile/cuda/kernels/macuda/gemm.$sm.cubin" \
            "$profile/cuda/kernels/cublaslt/gemm.$sm.cubin" \
            "$profile/cuda/kernels/cublaslt/gemm_batched_ptrarray.$sm.cubin"; do
            python3 "$repo/cuda/extract-cubin.py" "$image" --sm "$sm" >/dev/null
        done
        probe_usage=$("$profile/bin/vector_add" 2>&1) || true
        grep -qF -- '--probe-target' <<< "$probe_usage" || {
            printf 'Missing target probe for %s\n' "$sm" >&2
            exit 1
        }
    done
fi

shopt -s nullglob
plugins=("$payload/bin/"libggml-cuda.dylib)
if [[ -n $blackwell ]]; then
    plugins=("$ampere/bin/libggml-cuda.dylib" "$blackwell_profile/bin/libggml-cuda.dylib")
fi
for plugin in "${plugins[@]}"; do
    target=86
    [[ $plugin != */sm_120/* ]] || target=120
    python3 "$scripts/verify-backend.py" "$plugin" "$target" >&2
    # The plugin will use the host and target libraries from the extracted ZIP.
    while IFS= read -r rpath; do
        [[ $rpath == '@loader_path' ]] || install_name_tool -delete_rpath "$rpath" "$plugin"
    done < <(otool -l "$plugin" | awk '/cmd LC_RPATH/{getline; getline; print $2}')
    codesign --force --sign - "$plugin"
done

binaries=("$payload/bin/"*.dylib "$payload/bin/"*.so "$payload/bin/llama-completion")
if [[ -n $blackwell ]]; then
    binaries+=("$payload"/targets/*/bin/*.dylib "$payload"/targets/*/bin/*.so
        "$payload"/targets/*/bin/vector_add "$ampere/renderer/libvulkan_nouveau.dylib")
else
    binaries+=("$payload/bin/vector_add" "$payload/renderer/libvulkan_nouveau.dylib")
fi
for binary in "${binaries[@]}"; do
    [[ -L $binary ]] || codesign --verify --strict "$binary"
    while IFS= read -r dependency; do
        case "$dependency" in
            @rpath/*|@loader_path/*) [[ -f $payload/bin/${dependency#*/} ||
                -f ${binary%/*}/${dependency#*/} ||
                $dependency == '@rpath/libvulkan_nouveau.dylib' ]] ;;
            /usr/lib/*|/System/Library/*) ;;
            *) printf 'Unpackaged dependency %s in %s\n' "$dependency" "$binary" >&2; exit 1 ;;
        esac
    done < <(otool -L "$binary" | sed -n '2,$s/^[[:space:]]*\(.*\) (compatibility version.*$/\1/p')
done

{
    printf 'version=%s\nprofile=local-llm-inference\n' "$version"
    if [[ -n $blackwell ]]; then
        printf 'layout=multi-sm-v1\ntargets=sm_86,sm_120\n'
    else
        printf 'target=sm_86\n'
    fi
    grep -E '^(source_commit|renderer_source_revision|renderer_sha256)=' "$sdk/VERSION"
    grep -E '^(llama_tools_commit|llama_build_number|cuda_graphs)=' "$llama/VERSION"
} > "$payload/VERSION"
(
    cd "$payload"
    find . \( -name '.DS_Store' -o -name '._*' \) -delete
    find . -type l | LC_ALL=C sort | while IFS= read -r link; do
        target=$(readlink "$link")
        [[ $target != */* && -f $link ]]
        printf '%s\t%s\n' "${link#./}" "$target"
    done > SYMLINKS
    find . -type f ! -name SHA256SUMS | LC_ALL=C sort | while IFS= read -r file; do
        shasum -a 256 "${file#./}"
    done > SHA256SUMS
    shasum -a 256 -c SHA256SUMS >/dev/null
)
# Keep dylib aliases as symlinks in the ZIP so their contents stay relocatable.
(cd "$stage" && zip -q -r -y -X "$archive" "$package")
unzip -tq "$stage/$archive" >/dev/null
mv "$stage/$archive" "$out/"
printf '%s\n' "$out/$archive"
