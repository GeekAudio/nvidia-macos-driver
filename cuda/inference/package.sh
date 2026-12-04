#!/bin/bash
set -euo pipefail

[[ $# == 4 ]] || { printf '%s\n' 'Usage: package.sh <validated-sdk> <validated-llama> <vX.Y.Z> <output-directory>' >&2; exit 1; }
sdk=$(cd "$1" && pwd -P)
llama=$(cd "$2" && pwd -P)
version=$3
[[ $version =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]
mkdir -p "$4"
out=$(cd "$4" && pwd -P)
scripts=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$scripts/../.." && pwd -P)
package="hackintosh-cuda-inference-$version-macos-x86_64-sm86"
[[ ! -e $out/$package.tar.gz && ! -e $out/SHA256SUMS && ! -e $out/install.sh ]]

export COPYFILE_DISABLE=1
(cd "$sdk" && grep -qxF 'sdk_inputs=clean' VERSION &&
    grep -qxF 'target_gpu=RTX 3080 sm_86' VERSION && shasum -a 256 -c SHA256SUMS >/dev/null)
(cd "$llama" && grep -qxF 'cuda_graphs=enabled' VERSION && shasum -a 256 -c SHA256SUMS >/dev/null)
stage=$(mktemp -d "$out/.inference-stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
payload="$stage/$package"
mkdir -p "$payload/bin" "$payload/cuda/kernels/"{macuda,cublaslt}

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
chmod 755 "$payload/"{install.sh,llama-infer}

# The tested CUDA plugin carries a reference to its original SDK directory.
# Prefer the libraries shipped beside it after relocation.
plugin="$payload/bin/libggml-cuda.dylib"
while IFS= read -r rpath; do
    [[ $rpath == '@loader_path' ]] || install_name_tool -delete_rpath "$rpath" "$plugin"
done < <(otool -l "$plugin" | awk '/cmd LC_RPATH/{getline; getline; print $2}')
codesign --force --sign - "$plugin"
for binary in "$payload/bin/"*.dylib "$payload/bin/"*.so "$payload/bin/"{llama-completion,vector_add} "$payload/renderer/libvulkan_nouveau.dylib"; do
    [[ -L $binary ]] || codesign --verify --strict "$binary"
    while IFS= read -r dependency; do
        case "$dependency" in
            @rpath/*|@loader_path/*) [[ -f $payload/bin/${dependency#*/} ||
                $dependency == '@rpath/libvulkan_nouveau.dylib' ]] ;;
            /usr/lib/*|/System/Library/*) ;;
            *) printf 'Unpackaged dependency %s in %s\n' "$dependency" "$binary" >&2; exit 1 ;;
        esac
    done < <(otool -L "$binary" | sed -n '2,$s/^[[:space:]]*\(.*\) (compatibility version.*$/\1/p')
done

{
    printf 'version=%s\nprofile=local-llm-inference\ntarget=sm_86\n' "$version"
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
tar --no-mac-metadata -czf "$stage/$package.tar.gz" -C "$stage" "$package"
cp -p "$payload/install.sh" "$stage/install.sh"
(cd "$stage" && shasum -a 256 "$package.tar.gz" install.sh > SHA256SUMS)
mv "$stage/"{"$package.tar.gz",install.sh,SHA256SUMS} "$out/"
printf '%s\n' "$out/$package.tar.gz"
