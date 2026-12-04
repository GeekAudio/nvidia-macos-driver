#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO_ROOT=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)
BUILD_DIR="$REPO_ROOT/cuda/build"
OUTPUT_DIR="$REPO_ROOT/cuda/build/out"
ALLOW_DIRTY=0
RENDERER_ARCHIVE=
RENDERER_BUILD_DIR=
RENDERER_PROVENANCE=
RENDERER_SOURCE_DIR=
RENDERER_ARCHIVE_SHA256=e59b3183c53c9946fd123613bb06536a4a5c587120cb5383e62db6f1f672e4a1
RENDERER_MEMBER=pkgroot/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib
RENDERER_MEMBER_SHA256=90913f3c71aebe0648bdc6c69932bd4baf64a436edb528ac2c8f87fa568d0ff2
NAK_LICENSE_SHA256=344d0d185be8804581b98d3cabd08fb2361498e587120c9f2d2360b064c4af7a

usage() {
    cat <<'EOF'
Usage: cuda/package-sdk.sh [--build-dir DIR] [--output-dir DIR] [--allow-dirty]
                           [--renderer-archive NULLMOTH-3.1.tar.gz]
                           [--renderer-build-dir OUT --renderer-provenance FILE
                            [--renderer-source-dir DRIVER_CHECKOUT]]

Package an already-built x86_64 NVK CUDA compatibility SDK without building
the driver, fetching tools, or running GPU tests. Dirty SDK inputs need the
explicit --allow-dirty option and receive a unique dirty revision suffix.
The optional renderer archive must be the verified NullMoth v3.1 release.
The self-built renderer form accepts a build/build_nvk.sh output directory
and a local provenance file with exact binary hashes and hardware-test gates.
Use --renderer-source-dir when the renderer was built from a separate checkout.
EOF
}

while (($#)); do
    case "$1" in
        --build-dir)
            (($# >= 2)) || { usage >&2; exit 2; }
            BUILD_DIR=$2
            shift 2
            ;;
        --output-dir)
            (($# >= 2)) || { usage >&2; exit 2; }
            OUTPUT_DIR=$2
            shift 2
            ;;
        --renderer-archive)
            (($# >= 2)) || { usage >&2; exit 2; }
            [[ -z $RENDERER_ARCHIVE ]] || {
                printf 'package-sdk.sh: only one --renderer-archive may be supplied\n' >&2
                exit 2
            }
            RENDERER_ARCHIVE=$2
            shift 2
            ;;
        --renderer-build-dir)
            (($# >= 2)) || { usage >&2; exit 2; }
            [[ -z $RENDERER_BUILD_DIR ]] || {
                printf 'package-sdk.sh: only one --renderer-build-dir may be supplied\n' >&2
                exit 2
            }
            RENDERER_BUILD_DIR=$2
            shift 2
            ;;
        --renderer-provenance)
            (($# >= 2)) || { usage >&2; exit 2; }
            [[ -z $RENDERER_PROVENANCE ]] || {
                printf 'package-sdk.sh: only one --renderer-provenance may be supplied\n' >&2
                exit 2
            }
            RENDERER_PROVENANCE=$2
            shift 2
            ;;
        --renderer-source-dir)
            (($# >= 2)) || { usage >&2; exit 2; }
            [[ -z $RENDERER_SOURCE_DIR ]] || {
                printf 'package-sdk.sh: only one --renderer-source-dir may be supplied\n' >&2
                exit 2
            }
            RENDERER_SOURCE_DIR=$2
            shift 2
            ;;
        --allow-dirty)
            ALLOW_DIRTY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'package-sdk.sh: unknown argument: %s\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -n $RENDERER_ARCHIVE && ( -n $RENDERER_BUILD_DIR || -n $RENDERER_PROVENANCE ) ]]; then
    printf 'package-sdk.sh: upstream archive and self-built renderer options are mutually exclusive\n' >&2
    exit 2
fi
if [[ -n $RENDERER_BUILD_DIR && -z $RENDERER_PROVENANCE ]] ||
   [[ -z $RENDERER_BUILD_DIR && -n $RENDERER_PROVENANCE ]]; then
    printf 'package-sdk.sh: --renderer-build-dir and --renderer-provenance must be supplied together\n' >&2
    exit 2
fi
if [[ -n $RENDERER_SOURCE_DIR && -z $RENDERER_BUILD_DIR ]]; then
    printf 'package-sdk.sh: --renderer-source-dir requires --renderer-build-dir\n' >&2
    exit 2
fi

resolve_directory() {
    local requested=$1
    if [[ $requested != /* ]]; then
        requested="$PWD/$requested"
    fi
    (CDPATH='' cd -- "$requested" && pwd -P)
}

resolve_file() {
    local requested=$1
    local parent
    if [[ $requested != /* ]]; then
        requested="$PWD/$requested"
    fi
    parent=$(CDPATH='' cd -- "$(dirname "$requested")" && pwd -P) || return 1
    printf '%s/%s\n' "$parent" "$(basename "$requested")"
}

fail() {
    printf 'package-sdk.sh: %s\n' "$*" >&2
    exit 1
}

provenance_value() {
    local key=$1
    local file=$2
    local count
    count=$(awk -F= -v wanted="$key" '$1 == wanted { count++ } END { print count + 0 }' "$file")
    [[ $count == 1 ]] || fail "renderer provenance needs exactly one $key entry"
    awk -F= -v wanted="$key" '$1 == wanted { sub(/^[^=]*=/, ""); print }' "$file"
}

BUILD_DIR=$(resolve_directory "$BUILD_DIR") || fail 'build directory does not exist'
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR=$(resolve_directory "$OUTPUT_DIR") || fail 'cannot resolve output directory'

self_renderer_candidate=
self_renderer_raw_sha256=
self_renderer_sha256=
self_renderer_provenance_sha256=
self_renderer_test_report=
self_renderer_test_report_sha256=
self_renderer_virtual52_cubin=
if [[ -n $RENDERER_BUILD_DIR ]]; then
    RENDERER_BUILD_DIR=$(resolve_directory "$RENDERER_BUILD_DIR") || fail 'renderer build directory does not exist'
    RENDERER_SOURCE_DIR=$(resolve_directory "${RENDERER_SOURCE_DIR:-$REPO_ROOT}") ||
        fail 'renderer source directory does not exist'
    [[ $(git -C "$RENDERER_SOURCE_DIR" rev-parse --show-toplevel) == "$RENDERER_SOURCE_DIR" ]] ||
        fail 'renderer source directory must be the root of its checkout'
    RENDERER_PROVENANCE=$(resolve_file "$RENDERER_PROVENANCE") || fail 'renderer provenance path does not resolve'
    [[ -f $RENDERER_PROVENANCE && ! -L $RENDERER_PROVENANCE ]] ||
        fail "renderer provenance is missing or not a regular file: $RENDERER_PROVENANCE"
    for required_renderer_file in \
        libvulkan_nouveau.dylib source-inputs.txt exports.txt BUILD.txt nvk-rust-crates.txt mesa/docs/license.rst; do
        [[ -f $RENDERER_BUILD_DIR/$required_renderer_file && ! -L $RENDERER_BUILD_DIR/$required_renderer_file ]] ||
            fail "self-built renderer output is missing: $RENDERER_BUILD_DIR/$required_renderer_file"
    done
    renderer_signed_candidate="$RENDERER_BUILD_DIR/signed/libvulkan_nouveau.dylib"
    if [[ -f $renderer_signed_candidate && ! -L $renderer_signed_candidate ]]; then
        self_renderer_candidate=$renderer_signed_candidate
    else
        self_renderer_candidate="$RENDERER_BUILD_DIR/libvulkan_nouveau.dylib"
    fi

    self_renderer_schema=$(provenance_value schema "$RENDERER_PROVENANCE")
    [[ $self_renderer_schema == nvk-self-renderer-v1 ]] || fail "unsupported self-built renderer provenance schema: $self_renderer_schema"
    self_renderer_source_project=$(provenance_value source_project "$RENDERER_PROVENANCE")
    [[ -n $self_renderer_source_project ]] || fail 'renderer provenance source_project is empty'
    source_project_lower=$(tr '[:upper:]' '[:lower:]' <<< "$self_renderer_source_project")
    [[ $source_project_lower != *nullmoth/nvidia-macos-driver* ]] ||
        fail 'self-built renderer provenance must not claim the NullMoth upstream repository'
    self_renderer_source_revision=$(provenance_value source_revision "$RENDERER_PROVENANCE")
    [[ $self_renderer_source_revision =~ ^[0-9a-f]{40}$ ]] || fail 'renderer provenance source_revision must be a full 40-digit git commit'
    self_renderer_source_dirty=$(provenance_value source_dirty "$RENDERER_PROVENANCE")
    [[ $self_renderer_source_dirty == clean ]] || fail 'self-built renderer requires a clean source revision'
    self_renderer_builder_sha256=$(provenance_value build_script_sha256 "$RENDERER_PROVENANCE")
    [[ $self_renderer_builder_sha256 =~ ^[0-9a-f]{64}$ ]] || fail 'renderer provenance build_script_sha256 must be 64 hexadecimal digits'
    self_renderer_raw_sha256=$(provenance_value renderer_raw_sha256 "$RENDERER_PROVENANCE")
    [[ $self_renderer_raw_sha256 =~ ^[0-9a-f]{64}$ ]] || fail 'renderer provenance renderer_raw_sha256 must be 64 hexadecimal digits'
    self_renderer_sha256=$(provenance_value renderer_sha256 "$RENDERER_PROVENANCE")
    [[ $self_renderer_sha256 =~ ^[0-9a-f]{64}$ ]] || fail 'renderer provenance renderer_sha256 must be 64 hexadecimal digits'
    actual_renderer_raw_sha256=$(shasum -a 256 "$RENDERER_BUILD_DIR/libvulkan_nouveau.dylib" | awk '{print $1}')
    actual_renderer_sha256=$(shasum -a 256 "$self_renderer_candidate" | awk '{print $1}')
    [[ $actual_renderer_raw_sha256 == "$self_renderer_raw_sha256" ]] || fail 'raw renderer SHA-256 does not match renderer provenance'
    [[ $actual_renderer_sha256 == "$self_renderer_sha256" ]] || fail 'packaged renderer SHA-256 does not match renderer provenance'
    build_record_raw_prefix=$(sed -n 's/.*sha256 \([0-9a-f][0-9a-f]*\).*/\1/p' "$RENDERER_BUILD_DIR/BUILD.txt" | head -1)
    [[ ${#build_record_raw_prefix} == 8 && $self_renderer_raw_sha256 == "$build_record_raw_prefix"* ]] ||
        fail 'BUILD.txt raw renderer SHA prefix does not match the raw renderer'

    self_renderer_virtual52_sha256=$(provenance_value virtual52_sha256 "$RENDERER_PROVENANCE")
    [[ $self_renderer_virtual52_sha256 =~ ^[0-9a-f]{64}$ ]] || fail 'renderer provenance virtual52_sha256 must be 64 hexadecimal digits'
    self_renderer_virtual52_relative=$(provenance_value virtual52_cubin "$RENDERER_PROVENANCE")
    [[ $self_renderer_virtual52_relative != /* && $self_renderer_virtual52_relative != *../* &&
       $self_renderer_virtual52_relative != ../* && $self_renderer_virtual52_relative != */.. ]] ||
        fail 'virtual52_cubin must be a relative path inside the provenance directory'
    provenance_directory=$(dirname "$RENDERER_PROVENANCE")
    self_renderer_virtual52_cubin=$(resolve_file "$provenance_directory/$self_renderer_virtual52_relative") ||
        fail 'virtual52 cubin path does not resolve'
    [[ -f $self_renderer_virtual52_cubin && ! -L $self_renderer_virtual52_cubin ]] ||
        fail "raw virtual sm_52 cubin is missing or not a regular file: $self_renderer_virtual52_cubin"
    actual_virtual52_sha256=$(shasum -a 256 "$self_renderer_virtual52_cubin" | awk '{print $1}')
    [[ $actual_virtual52_sha256 == "$self_renderer_virtual52_sha256" ]] || fail 'raw virtual sm_52 cubin SHA-256 does not match renderer provenance'
    [[ $(provenance_value virtual52_gate "$RENDERER_PROVENANCE") == PASS ]] || fail 'renderer virtual sm_52 hardware gate did not pass'
    [[ $(provenance_value external_call_gate "$RENDERER_PROVENANCE") == PASS ]] || fail 'renderer external-call hardware gate did not pass'
    self_renderer_external_call_values=$(provenance_value external_call_values "$RENDERER_PROVENANCE")
    self_renderer_external_call_pass=${self_renderer_external_call_values%%/*}
    self_renderer_external_call_total=${self_renderer_external_call_values#*/}
    [[ $self_renderer_external_call_pass =~ ^[1-9][0-9]*$ &&
       $self_renderer_external_call_pass == "$self_renderer_external_call_total" ]] ||
        fail 'external_call_values must report a nonzero N/N pass count'
    [[ $(provenance_value numba_sin_gate "$RENDERER_PROVENANCE") == PASS ]] || fail 'renderer Numba sin gate did not pass'
    self_renderer_numba_sin_count=$(provenance_value numba_sin_count "$RENDERER_PROVENANCE")
    [[ $self_renderer_numba_sin_count =~ ^[1-9][0-9]*$ ]] || fail 'numba_sin_count must be positive'
    self_renderer_numba_sin_error=$(provenance_value numba_sin_max_abs_error "$RENDERER_PROVENANCE")
    [[ $self_renderer_numba_sin_error =~ ^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]] || fail 'numba_sin_max_abs_error must be numeric'
    [[ $(provenance_value numba_sin_guard "$RENDERER_PROVENANCE") == PASS ]] || fail 'renderer Numba sin guard check did not pass'
    [[ $(provenance_value numba_nextafter_gate "$RENDERER_PROVENANCE") == PASS ]] || fail 'renderer Numba nextafter gate did not pass'
    self_renderer_numba_nextafter_count=$(provenance_value numba_nextafter_count "$RENDERER_PROVENANCE")
    [[ $self_renderer_numba_nextafter_count =~ ^[1-9][0-9]*$ ]] || fail 'numba_nextafter_count must be positive'
    [[ $(provenance_value numba_nextafter_bitwise "$RENDERER_PROVENANCE") == PASS ]] || fail 'renderer Numba nextafter bitwise check did not pass'
    self_renderer_test_report_relative=$(provenance_value test_report "$RENDERER_PROVENANCE")
    [[ $self_renderer_test_report_relative != /* && $self_renderer_test_report_relative != *../* && $self_renderer_test_report_relative != ../* ]] ||
        fail 'test_report must be a relative path inside the provenance directory'
    provenance_directory=$(dirname "$RENDERER_PROVENANCE")
    self_renderer_test_report=$(resolve_file "$provenance_directory/$self_renderer_test_report_relative") || fail 'renderer test report path does not resolve'
    [[ -f $self_renderer_test_report && ! -L $self_renderer_test_report ]] ||
        fail "renderer raw hardware test report is missing or not a regular file: $self_renderer_test_report"
    self_renderer_test_report_sha256=$(shasum -a 256 "$self_renderer_test_report" | awk '{print $1}')
    self_renderer_provenance_sha256=$(shasum -a 256 "$RENDERER_PROVENANCE" | awk '{print $1}')
fi

git_commit=$(git -C "$REPO_ROOT" rev-parse HEAD)
[[ $git_commit =~ ^[0-9a-f]{40}$ ]] || fail 'cannot determine the source commit'
git_short=${git_commit:0:12}

# Track the source and packaging inputs for this SDK.
git_input_paths=(
    LICENSE
    cuda/
    licenses/nvk-rust-crates.txt
    dlss/elfhost.c
    dlss/elfhost.h
    dlss/lnxlibc.c
    dlss/lnxlibc.h
    dlss/zstd/
)
dirty_inputs=$(git -C "$REPO_ROOT" status --porcelain=v1 --untracked-files=all \
    --ignore-submodules=all -- "${git_input_paths[@]}")
git_dirty=0
[[ -z $dirty_inputs ]] || git_dirty=1

if ((git_dirty && !ALLOW_DIRTY)); then
    printf 'Dirty SDK inputs:\n%s\n' "$dirty_inputs" >&2
    fail 'SDK inputs are dirty; commit them or pass --allow-dirty for a clearly labeled local snapshot'
fi

if ((git_dirty)); then
    dirty_suffix="$(date -u '+dirty-%Y%m%dT%H%M%SZ')-pid$$"
    revision="$git_short-$dirty_suffix"
    tree_state=dirty
else
    revision=$git_short
    tree_state=clean
fi

if [[ -n $RENDERER_ARCHIVE ]]; then
    revision="${revision}-nvk3.1"
elif [[ -n $RENDERER_BUILD_DIR ]]; then
    revision="${revision}-nvk-self-${self_renderer_sha256:0:8}"
fi

package_name="nvk-cuda-sdk-sm86-macos-x86_64-$revision"
archive_name="$package_name.tar.gz"
archive_path="$OUTPUT_DIR/$archive_name"
checksum_path="$archive_path.sha256"
[[ ! -e $archive_path && ! -L $archive_path ]] || fail "refusing to replace $archive_path"
[[ ! -e $checksum_path && ! -L $checksum_path ]] || fail "refusing to replace $checksum_path"

for tool in clang codesign lipo otool python3 shasum sort tar; do
    command -v "$tool" >/dev/null 2>&1 || fail "required macOS tool is missing: $tool"
done

renderer_archive_listing=
renderer_archive_checksums=
renderer_archive_member_count() {
    awk -v member="$1" '$0 == member { count++ } END { print count + 0 }' \
        <<< "$renderer_archive_listing"
}
renderer_archive_member_sha256() {
    local member=$1
    local relative=${member#pkgroot/}
    local digest
    digest=$(awk -v path="$relative" \
        '$2 == path { count++; value = $1 } END { if (count != 1) exit 1; print value }' \
        <<< "$renderer_archive_checksums") || return 1
    [[ $digest =~ ^[0-9a-f]{64}$ ]] || return 1
    printf '%s\n' "$digest"
}

if [[ -n $RENDERER_ARCHIVE ]]; then
    RENDERER_ARCHIVE=$(resolve_file "$RENDERER_ARCHIVE") || fail 'renderer archive path does not resolve'
    [[ -f $RENDERER_ARCHIVE && ! -L $RENDERER_ARCHIVE ]] ||
        fail "renderer archive is missing or not a regular file: $RENDERER_ARCHIVE"
    actual_archive_sha256=$(shasum -a 256 "$RENDERER_ARCHIVE" | awk '{print $1}')
    [[ $actual_archive_sha256 == "$RENDERER_ARCHIVE_SHA256" ]] ||
        fail "renderer archive SHA-256 mismatch: $actual_archive_sha256"
    renderer_archive_listing=$(tar -tzf "$RENDERER_ARCHIVE") ||
        fail 'cannot list the renderer archive'
    [[ $(renderer_archive_member_count pkgroot/SHA256SUMS) == 1 ]] ||
        fail 'renderer archive must contain exactly one pkgroot/SHA256SUMS'
    renderer_archive_checksums=$(tar -xOzf "$RENDERER_ARCHIVE" pkgroot/SHA256SUMS) ||
        fail 'cannot read upstream renderer checksums'
    renderer_members=(
        "$RENDERER_MEMBER"
        pkgroot/licenses/Mesa-license.rst
        pkgroot/licenses/NOTICE.txt
        pkgroot/licenses/NullMoth-LICENSE-PolyForm-Noncommercial-1.0.0.txt
    )
    for member in "${renderer_members[@]}"; do
        [[ $(renderer_archive_member_count "$member") == 1 ]] ||
            fail "renderer archive must contain exactly one $member"
        renderer_member_sha=$(renderer_archive_member_sha256 "$member") ||
            fail "upstream checksum manifest has no unique SHA-256 for $member"
        if [[ $member == "$RENDERER_MEMBER" && $renderer_member_sha != "$RENDERER_MEMBER_SHA256" ]]; then
            fail "upstream manifest renderer hash mismatch: $renderer_member_sha"
        fi
    done
    verify_nak_license_sha=$(shasum -a 256 "$REPO_ROOT/licenses/nvk-rust-crates.txt" | awk '{print $1}')
    [[ $verify_nak_license_sha == "$NAK_LICENSE_SHA256" ]] ||
        fail "pinned NullMoth NAK license notice differs from v3.1 source: $verify_nak_license_sha"
fi

required_build_files=(
    libcuda_nvk.dylib
    libcudart_nvk.dylib
    libcublas_nvk.dylib
    libcublasLt_nvk.dylib
    libcudnn_nvk.dylib
    libcufft_nvk.dylib
    libcurand_nvk.dylib
    libcusparse_nvk.dylib
    libcusolver_nvk.dylib
    libnvvm_nvk.dylib
    libnvrtc_nvk.dylib
    libnvJitLink_nvk.dylib
    libcupti_nvk.dylib
    cuda_kernel_trace_gpu
    cupti_runtime_driver_join_gpu
    ptxjit
    cuda_jit_flags_gpu
    driver_link_max_registers_gpu
    nvvm_compile
    nvrtc_compile
    nvjitlink_worker
    nvvm_abi
    nvvm_vector
    driver_link
    driver_library
    driver_module_introspection
    stream_metadata_identity_gpu
    stream_metadata_identity_gpu_ptds
    runtime_library
    driver_proc_address
    driver_copy3d
    driver_copy3d_ptds
    driver_copy2d
    driver_copy2d_ptds
    driver_vmm
    runtime_graph_dependencies
    nvrtc_compile_run
    nvrtc_extended_abi
    nvrtc_pch_artifact
    nvrtc_flow_callback
    nvrtc_type_name
    nvrtc_lto
    nvjitlink_public
    vector_add
    function_resources
    matmul
    runtime_matmul
    gemm_ex
    cublas_gemm_batched_ex
    cublas_strsm_batched
    cublas_geqrf_batched_gpu
    cublas_gels_batched_gpu
    cublas_dgemm_double_gpu
    cublas_complex_gemm_gpu
    cublas_vectors
    cublas_vectors_double
    cublas_reductions
    cublas_reductions_double
    cublas_complex_dot_gpu
    cublas_complex_gemv_gpu
    cublas_gemv_strided_batched_gpu
    cublas_trsm_typed_gpu
    cublas_lu_batched_gpu
    cublaslt_matmul
    blas_handle
    default_stream_handles
    pitched_copy
    pitched_copy3d
    pitched_copy3d_ptds
    pitched_memset
    pitched_memset_ptds
    driver_memset_16_32
    driver_memset_16_32_ptds
    cuda_graph_memset_nodes
    pitched_alloc
    device_attributes
    device_pci
    device_flags
    device_va_guard
    device_max_allocation_size
    device_reset
    runtime_capabilities
    occupancy
    ggml_scale_driver
    runtime_vector_add
    cudnn_forward
    cudnn_backward
    cudnn_graph
    cudnn_softmax
    cudnn_activation
    cudnn_metadata
    cudnn_rnn_descriptor
    cudnn_rnn_lstm_f32_cuda
    cudnn_rnn_lstm_training_f32_cuda
    cudnn_reorder_filter_gpu
    cudnn_graph_cuda
    cudnn_spatial_transformer_gpu
    cudnn_runtime_error
    cudnn_gnn_agg_simple_cuda
    cudnn_gnn_mha_gat_cuda
    cudnn_gnn_mha_gat_backward_cuda
    cudnn_gnn_mha_gat_v2_cuda
    cudnn_gnn_mha_gat_v2_backward_cuda
    cudnn_attn_f32_gpu_regression
    cudnn_mha_training_f32_gpu_regression
    cudnn_mha_training_projected_f32_gpu_regression
    cudnn_b2b_causal_conv1d_gpu
    cudnn_fft_causal_conv1d_gpu
    cudnn_fft_causal_conv1d_backward_gpu
    cudnn_longfft_causal_conv1d_size_query
    cudnn_longfft_causal_conv1d_gpu
    cudnn_legacy_fusedops_bn_finalize_gpu
    cudnn_rnn_tanh_f32_cuda
    cudnn_rnn_tanh_training_f32_cuda
    cudnn_rnn_dynamic_f32_cuda
    cudnn_gnn_agg_maxmin_cuda
    cudnn_ctc_gpu_regression
    cudnn_causal_conv1d_gpu_regression
    cudnn_causal_conv1d_nwh_gpu_regression
    cudnn_seq_data
    cudnn_error_callback
    cudnn_transform_tensor
    cudnn_transform_tensor_ex
    cudnn_derive_filter_regression
    cudnn_folded_conv_backward_data_probe
    cudnn_conv2d_backward_fft_gpu
    cudnn_im2col
    cudnn_normalization
    cudnn_lrn_reference
    cudnn_divnorm_cpu_oracle
    cudnn_divnorm_gpu
    cudnn_reduce
    cudnn_reduce_half_float
    cudnn_dropout
    cudnn_convolution_bias_activation
    cudnn_pooling
    cudnn_batchnorm
    cudnn_batchnorm_ex
    cudnn_batchnorm_training_mixed_gpu
    cudnn_batchnorm_inference_mixed_gpu
    cudnn_norm
    cudnn_norm_backward
    cudnn_sdpa
    clang_host_vector_add
    runtime_launch_config
    legacy_argument_sizes
    stream_events
    cuda_graph
    stream_capture_dependencies_cpu
    stream_capture_to_graph_cpu
    stream_capture_to_graph_rtx
    stream_capture_dependencies_resolver
    cuda_graph_clone
    cuda_graph_child
    cuda_graph_mutation
    cuda_graph_node_set_params
    cuda_graph_exec_kernel_params
    cuda_graph_kernel_node_params_gpu
    cuda_graph_kernel_node_params_runtime_gpu
    cuda_graph_exec_event_setters
    cuda_graph_node_enabled
    cuda_profiler_control
    cuda_device_discovery_threads
    cuda_host_function
    cuda_multihost_graph
    generic_address_spaces
    graph_dot
    library_streams
    async_memory
    memory_pools
    graph_memory
    fft
    fft_double
    fft_plan_many
    fft_xt_workarea
    cufft_library_metadata
    cufft_plan_many64_abi
    cufft_plan_many64_gpu
    cufft_rank3_cpu
    cufft_plan3d_abi
    cufft_plan3d_c2c_gpu
    cufft_plan3d_z2z_gpu
    cufft_plan3d_real_gpu
    cufft_rank3_real_cpu
    cufft_plan3d_real64_gpu
    cufft_plan3d_padded_gpu
    cufft_embedded_complex_gpu
    cufft_rank3_real64_cpu
    cufft_estimate_cpu
    cudnn_op_tensor
    cudnn_tensor_utilities
    curand_philox
    cusparse_spmv
    cusparse_spmm
    cusparse_coo
    cusparse_spsv
    cusparse_legacy_gpu
    cusparse_csrgeam2_gpu
    cusparse_bsrmm_gpu
    cusparse_bsrsv2_gpu
    cusparse_bsrsv2_complex_gpu
    cusparse_bsrsm2_gpu
    cusparse_bsrsv2_oracle_test
    cusparse_legacy_sort_gpu
    cusparse_legacy_csr_sort_gpu
    cusparse_spsm_gpu
    cusparse_sddmm_gpu
    cusparse_spgemm
    cusolver_cholesky
    cusolver_cholesky_batched_gpu
    cusolver_complex_cholesky_gpu
    cusolver_potri
    cusolver_lu
    cusolver_complex_lu_gpu
    cusolver_qr
    cusolver_xgeqrf_generic_gpu
    cusolver_complex_geqrf_gpu
    cusolver_complex_ungqr_gpu
    cusolver_complex_unmqr_gpu
    cusolver_eigen_gpu
    cusolver_eigen_oracle_test
    cusolver_syevj_gpu
    cusolver_gesvda_gpu
    cusolver_sytrs_gpu
    cusolver_gesvdj_gpu
    cusolver_gesvda_oracle_test
    cusolver_orgqr
    cusolver_ormqr
    cusolver_gesvd_gpu
    cusolver_complex_gesvd_gpu
    make_nvfatbin
    make_module_fatbin
    module_fatbin_gpu
    host_register
)
for name in "${required_build_files[@]}"; do
    [[ -f $BUILD_DIR/$name && ! -L $BUILD_DIR/$name ]] || fail "missing built file: $BUILD_DIR/$name"
done

stage=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cuda-sdk-stage.XXXXXX")
temporary_archive="$OUTPUT_DIR/.$archive_name.tmp.$$"
temporary_checksum="$OUTPUT_DIR/.$archive_name.sha256.tmp.$$"
published_archive=

cleanup() {
    rm -rf "$stage"
    rm -f "$temporary_archive" "$temporary_checksum"
    if [[ -n $published_archive && -e $published_archive && ! -e $checksum_path ]]; then
        rm -f "$published_archive"
    fi
}
trap cleanup EXIT

package_root="$stage/$package_name"
mkdir -p \
    "$package_root/bin" \
    "$package_root/include" \
    "$package_root/examples" \
    "$package_root/tests" \
    "$package_root/dlss" \
    "$package_root/cuda/kernels/macuda" \
    "$package_root/cuda/kernels/cudnn" \
    "$package_root/cuda/kernels/cufft" \
    "$package_root/cuda/kernels/cusolver" \
    "$package_root/licenses/macuda"

copy_built() {
    local name=$1
    install -m 755 "$BUILD_DIR/$name" "$package_root/bin/$name"
}

copy_source() {
    local source=$1
    local destination=$2
    local mode=${3:-644}
    local source_dir=${4:-$REPO_ROOT}
    [[ -f $source_dir/$source && ! -L $source_dir/$source ]] ||
        fail "missing or non-regular source input: $source"
    mkdir -p "$(dirname "$package_root/$destination")"
    install -m "$mode" "$source_dir/$source" "$package_root/$destination"
}

for name in "${required_build_files[@]}"; do
    copy_built "$name"
done

for link in libcuda libcudart libcublas libcublasLt libcudnn libcufft libcurand libcusparse libcusolver libnvvm libnvrtc libnvJitLink libcupti; do
    ln -s "${link}_nvk.dylib" "$package_root/bin/$link.dylib"
    [[ $(readlink "$package_root/bin/$link.dylib") == "${link}_nvk.dylib" &&
        -e $package_root/bin/$link.dylib ]] || fail "invalid compatibility symlink: $link.dylib"
done

copy_source cuda/cuda_subset.h include/cuda_subset.h
copy_source cuda/cuda_subset.h include/cuda.h
copy_source cuda/include/cuda_runtime.h include/cuda_runtime.h
copy_source cuda/include/cuda_runtime_api.h include/cuda_runtime_api.h
copy_source cuda/include/cuda_profiler_api.h include/cuda_profiler_api.h
for header in cupti.h cupti_activity.h cupti_result.h cupti_version.h; do
    copy_source "cuda/include/$header" "include/$header"
done
copy_source cuda/include/cublas_v2.h include/cublas_v2.h
copy_source cuda/include/cuComplex.h include/cuComplex.h
copy_source cuda/include/library_types.h include/library_types.h
copy_source cuda/include/cusparse.h include/cusparse.h
copy_source cuda/include/cusolver_common.h include/cusolver_common.h
copy_source cuda/include/cusolverDn.h include/cusolverDn.h
copy_source cuda/include/cublasLt.h include/cublasLt.h
copy_source cuda/include/cudnn.h include/cudnn.h
copy_source cuda/include/cudnn_graph.h include/cudnn_graph.h
copy_source cuda/include/cudnn_backend.h include/cudnn_backend.h
copy_source cuda/include/cudnn_gnn_ops.h include/cudnn_gnn_ops.h
copy_source cuda/include/cudnn_gnn_mha_gat.h include/cudnn_gnn_mha_gat.h
copy_source cuda/include/cudnn_gnn_mha_gat_backward.h include/cudnn_gnn_mha_gat_backward.h
copy_source cuda/include/cudnn_gnn_mha_gat_v2.h include/cudnn_gnn_mha_gat_v2.h
copy_source cuda/include/cudnn_gnn_mha_gat_v2_backward.h include/cudnn_gnn_mha_gat_v2_backward.h
copy_source cuda/include/cudnn_attn.h include/cudnn_attn.h
copy_source cuda/include/cudnn_subquadratic_ops.h include/cudnn_subquadratic_ops.h
copy_source cuda/include/cudnn_fft_causal_conv1d.h include/cudnn_fft_causal_conv1d.h
copy_source cuda/include/cudnn_fft_causal_conv1d_backward.h include/cudnn_fft_causal_conv1d_backward.h
copy_source cuda/include/cudnn_longfft_causal_conv1d.h include/cudnn_longfft_causal_conv1d.h
copy_source cuda/include/cufft.h include/cufft.h
copy_source cuda/include/cufftXt.h include/cufftXt.h
copy_source cuda/include/curand.h include/curand.h
copy_source cuda/include/nvvm.h include/nvvm.h
copy_source cuda/include/nvrtc.h include/nvrtc.h
copy_source cuda/include/nvJitLink.h include/nvJitLink.h

copy_source cuda/vector_add.c examples/vector_add.c
copy_source cuda/matmul.c examples/matmul.c
copy_source cuda/runtime_vector_add.cpp examples/runtime_vector_add.cpp
copy_source cuda/tests/runtime_matmul.c tests/runtime_matmul.c
copy_source cuda/tests/gemm_ex.c tests/gemm_ex.c
copy_source cuda/tests/cublas_gemm_batched_ex.c tests/cublas_gemm_batched_ex.c
copy_source cuda/tests/cublas_strsm_batched.c tests/cublas_strsm_batched.c
copy_source cuda/tests/cublas_geqrf_batched_gpu.c tests/cublas_geqrf_batched_gpu.c
copy_source cuda/tests/cublas_geqrf_batched_official_abi.c tests/cublas_geqrf_batched_official_abi.c
copy_source cuda/tests/build_cublas_geqrf_batched_host_fixtures.sh tests/build_cublas_geqrf_batched_host_fixtures.sh 755
copy_source cuda/tests/cublas_gels_batched_gpu.c tests/cublas_gels_batched_gpu.c
copy_source cuda/tests/cublas_gels_batched_official_abi.c tests/cublas_gels_batched_official_abi.c
copy_source cuda/tests/build_cublas_gels_batched_host_fixtures.sh tests/build_cublas_gels_batched_host_fixtures.sh 755
copy_source cuda/tests/cublas_dgemm_double_gpu.c tests/cublas_dgemm_double_gpu.c
copy_source cuda/tests/cublas_dgemm_double_abi.c tests/cublas_dgemm_double_abi.c
copy_source cuda/tests/cublas_complex_gemm_gpu.c tests/cublas_complex_gemm_gpu.c
copy_source cuda/tests/cublas_complex_gemm_abi.c tests/cublas_complex_gemm_abi.c
copy_source cuda/tests/cublas_vectors.c tests/cublas_vectors.c
copy_source cuda/tests/cublas_vectors_double.c tests/cublas_vectors_double.c
copy_source cuda/tests/cublas_reductions.c tests/cublas_reductions.c
copy_source cuda/tests/cublas_reductions_double.c tests/cublas_reductions_double.c
copy_source cuda/tests/cublas_complex_dot_gpu.c tests/cublas_complex_dot_gpu.c
copy_source cuda/tests/cublas_complex_dot_abi.c tests/cublas_complex_dot_abi.c
copy_source cuda/tests/cublas_complex_gemv_gpu.c tests/cublas_complex_gemv_gpu.c
copy_source cuda/tests/cublas_gemv_strided_batched_gpu.c tests/cublas_gemv_strided_batched_gpu.c
copy_source cuda/tests/cublas_trsm_typed_gpu.c tests/cublas_trsm_typed_gpu.c
copy_source cuda/tests/cublas_trsm_typed_abi.c tests/cublas_trsm_typed_abi.c
copy_source cuda/tests/cublas_trsm_typed_oracle.c tests/cublas_trsm_typed_oracle.c
copy_source cuda/tests/cublas_trsm_typed_oracle.h tests/cublas_trsm_typed_oracle.h
copy_source cuda/tests/cublas_lu_batched_gpu.c tests/cublas_lu_batched_gpu.c
copy_source cuda/tests/cublas_lu_batched_official_abi.c tests/cublas_lu_batched_official_abi.c
copy_source cuda/tests/cublas_complex_gemv_abi.c tests/cublas_complex_gemv_abi.c
copy_source cuda/tests/cublaslt_matmul.c tests/cublaslt_matmul.c
for component in blas_handle default_stream_handles pitched_copy pitched_copy3d pitched_memset pitched_alloc device_attributes device_pci device_flags; do
    copy_source "cuda/tests/$component.c" "tests/$component.c"
done
copy_source cuda/tests/runtime_capabilities.c tests/runtime_capabilities.c
copy_source cuda/tests/occupancy.cpp tests/occupancy.cpp
copy_source cuda/tests/occupancy_kernel.cu tests/occupancy_kernel.cu
copy_source cuda/runtime_occupancy.c cuda/runtime_occupancy.c
for component in README.md CMakeLists.txt build-backend.cmake ggml_graph_client.cpp ggml_q4k_preflight.cpp \
    source.sha256 quantize-registration-abi.txt quantize-split-glue.c.in assemble-quantize-split.py \
    prepare-cuda-max-allocation-adapter.py ggml_cuda_max_allocation_preflight.cpp trace-graph-replay.c; do
    copy_source "cuda/tests/ggml-graph/$component" "tests/ggml-graph/$component"
done
copy_source cuda/tests/ggml-graph/build-operator-probe.sh tests/ggml-graph/build-operator-probe.sh 755
copy_source cuda/tests/ggml-graph/build-quantize-split.sh tests/ggml-graph/build-quantize-split.sh 755
copy_source cuda/tests/ggml-graph/build-cuda-max-allocation-adapter.sh tests/ggml-graph/build-cuda-max-allocation-adapter.sh 755
copy_source cuda/tests/ggml-graph/stage-llama-framework.py tests/ggml-graph/stage-llama-framework.py 755
copy_source cuda/kernels/compile-cu-object.sh bin/compile-cu-object 755
copy_source cuda/tests/verify_host_entries_test.py tests/verify_host_entries_test.py
copy_source cuda/kernels/verify_host_entries.py bin/verify_host_entries.py 755
for component in README.md scale_driver.c scale_ggml_wrapper.cpp scale.sm_86.cubin LICENSE.llama.cpp; do
    copy_source "cuda/tests/llama-scale/$component" "tests/llama-scale/$component"
done
for component in rebuild-scale.sh run_ggml_wrapper.sh; do
    copy_source "cuda/tests/llama-scale/$component" "tests/llama-scale/$component" 755
done
copy_source cuda/tests/function_resources.c tests/function_resources.c
copy_source cuda/tests/cudnn_forward.c tests/cudnn_forward.c
copy_source cuda/tests/cudnn_backward.c tests/cudnn_backward.c
copy_source cuda/tests/cudnn_graph.c tests/cudnn_graph.c
copy_source cuda/tests/cudnn_norm.c tests/cudnn_norm.c
copy_source cuda/tests/cudnn_norm_backward.c tests/cudnn_norm_backward.c
copy_source cuda/tests/cudnn_sdpa.cpp tests/cudnn_sdpa.cpp
copy_source cuda/tests/cudnn_softmax.c tests/cudnn_softmax.c
copy_source cuda/tests/cudnn_activation.c tests/cudnn_activation.c
copy_source cuda/tests/cudnn_metadata.c tests/cudnn_metadata.c
copy_source cuda/tests/cudnn_rnn_descriptor.c tests/cudnn_rnn_descriptor.c
copy_source cuda/tests/cudnn_graph_cuda.c tests/cudnn_graph_cuda.c
copy_source cuda/cudnn_api_lock.h cuda/cudnn_api_lock.h
copy_source cuda/cudnn_rnn_descriptor.c cuda/cudnn_rnn_descriptor.c
copy_source cuda/cudnn_rnn_execute.c cuda/cudnn_rnn_execute.c
copy_source cuda/cudnn_rnn_backward_execute.c cuda/cudnn_rnn_backward_execute.c
copy_source cuda/cudnn_rnn_tanh_training_internal.h cuda/cudnn_rnn_tanh_training_internal.h
copy_source cuda/cudnn_reorder_internal.h cuda/cudnn_reorder_internal.h
copy_source cuda/tests/cudnn_reorder_filter_gpu.c tests/cudnn_reorder_filter_gpu.c
copy_source cuda/tests/cudnn_reorder_filter_abi.c tests/cudnn_reorder_filter_abi.c
copy_source cuda/tests/cudnn_reorder_filter_no_reorder_oracle.c tests/cudnn_reorder_filter_no_reorder_oracle.c
for file in cudnn_rnn_lstm_f32_cuda.c cudnn_rnn_lstm_f32_official_abi.c \
    cudnn_rnn_lstm_f32_oracle.c cudnn_rnn_lstm_f32_oracle.h \
    cudnn_rnn_lstm_f32_oracle_test.c cudnn_rnn_lstm_f32_test_data.h \
    cudnn_rnn_lstm_training_f32_cuda.c cudnn_rnn_lstm_backward_f32_official_abi.c \
    cudnn_rnn_lstm_backward_f32_oracle.c cudnn_rnn_lstm_backward_f32_oracle.h \
    cudnn_rnn_lstm_backward_f32_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/cudnn_spatial_transformer_gpu.c tests/cudnn_spatial_transformer_gpu.c
copy_source cuda/tests/cudnn_spatial_transformer_oracle.c tests/cudnn_spatial_transformer_oracle.c
copy_source cuda/tests/cudnn_spatial_transformer_official_abi.c tests/cudnn_spatial_transformer_official_abi.c
copy_source cuda/tests/cudnn_runtime_error.c tests/cudnn_runtime_error.c
copy_source cuda/cudnn_spatial_transformer.c cuda/cudnn_spatial_transformer.c
copy_source cuda/cudnn_gnn_ops.c cuda/cudnn_gnn_ops.c
copy_source cuda/tests/cudnn_gnn_agg_simple_cuda.c tests/cudnn_gnn_agg_simple_cuda.c
copy_source cuda/tests/cudnn_gnn_agg_simple_cpu_oracle.c tests/cudnn_gnn_agg_simple_cpu_oracle.c
copy_source cuda/tests/cudnn_gnn_agg_simple_official_abi.c tests/cudnn_gnn_agg_simple_official_abi.c
copy_source cuda/cudnn_gnn_mha_gat.c cuda/cudnn_gnn_mha_gat.c
copy_source cuda/cudnn_gnn_mha_gat_backward.c cuda/cudnn_gnn_mha_gat_backward.c
for file in cudnn_gnn_mha_gat_backward_cuda.c cudnn_gnn_mha_gat_backward_local_abi.c \
    cudnn_gnn_mha_gat_backward_official_abi.c cudnn_gnn_mha_gat_backward_oracle.c \
    cudnn_gnn_mha_gat_backward_oracle.h cudnn_gnn_mha_gat_backward_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
for file in cudnn_gnn_mha_gat_cuda.c cudnn_gnn_mha_gat_local_abi.c \
    cudnn_gnn_mha_gat_official_abi.c cudnn_gnn_mha_gat_oracle.c \
    cudnn_gnn_mha_gat_oracle.h cudnn_gnn_mha_gat_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/run_cudnn_gnn_mha_gat_cuda.sh tests/run_cudnn_gnn_mha_gat_cuda.sh 755
copy_source cuda/cudnn_gnn_mha_gat_v2.c cuda/cudnn_gnn_mha_gat_v2.c
for file in cudnn_gnn_mha_gat_v2_cuda.c cudnn_gnn_mha_gat_v2_local_abi.c \
    cudnn_gnn_mha_gat_v2_official_abi.c cudnn_gnn_mha_gat_v2_oracle.c \
    cudnn_gnn_mha_gat_v2_oracle.h cudnn_gnn_mha_gat_v2_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/cudnn_gnn_mha_gat_v2_backward.c cuda/cudnn_gnn_mha_gat_v2_backward.c
for file in cudnn_gnn_mha_gat_v2_backward_cuda.c cudnn_gnn_mha_gat_v2_backward_local_abi.c \
    cudnn_gnn_mha_gat_v2_backward_official_abi.c cudnn_gnn_mha_gat_v2_backward_oracle.c \
    cudnn_gnn_mha_gat_v2_backward_oracle.h cudnn_gnn_mha_gat_v2_backward_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/cudnn_attn.c cuda/cudnn_attn.c
copy_source cuda/cudnn_attn_training.c cuda/cudnn_attn_training.c
copy_source cuda/cudnn_attn_training_internal.h cuda/cudnn_attn_training_internal.h
copy_source cuda/kernels/cudnn/mha_training_f32.cu cuda/kernels/cudnn/mha_training_f32.cu
copy_source cuda/kernels/cudnn/mha_training_f32.ptx cuda/kernels/cudnn/mha_training_f32.ptx
copy_source cuda/kernels/cudnn/mha_training_f32.sm_86.cubin cuda/kernels/cudnn/mha_training_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/mha_training_f32_abi.h cuda/kernels/cudnn/mha_training_f32_abi.h
copy_source cuda/kernels/cudnn/build_mha_training_f32_ptx.sh cuda/kernels/cudnn/build_mha_training_f32_ptx.sh 755
copy_source cuda/kernels/cudnn/build_mha_training_f32_cubin.sh cuda/kernels/cudnn/build_mha_training_f32_cubin.sh 755
for file in cudnn_attn_f32_gpu_regression.c cudnn_attn_f32_oracle.c \
    cudnn_attn_f32_oracle.h cudnn_attn_f32_oracle_test.c cudnn_attn_official_abi.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/run_cudnn_attn_f32_gpu_regression.sh \
    tests/run_cudnn_attn_f32_gpu_regression.sh 755
copy_source cuda/tests/cudnn_mha_training_f32_gpu_regression.c tests/cudnn_mha_training_f32_gpu_regression.c
copy_source cuda/tests/cudnn_mha_training_f32_oracle.c tests/cudnn_mha_training_f32_oracle.c
copy_source cuda/tests/cudnn_mha_training_f32_oracle.h tests/cudnn_mha_training_f32_oracle.h
copy_source cuda/tests/cudnn_mha_training_f32_oracle_test.c tests/cudnn_mha_training_f32_oracle_test.c
copy_source cuda/tests/run_cudnn_mha_training_f32_gpu_regression.sh tests/run_cudnn_mha_training_f32_gpu_regression.sh 755
copy_source cuda/cudnn_b2b_causal_conv1d_fwd.c cuda/cudnn_b2b_causal_conv1d_fwd.c
copy_source cuda/cudnn_fft_causal_conv1d_fwd.c cuda/cudnn_fft_causal_conv1d_fwd.c
copy_source cuda/cudnn_fft_causal_conv1d_bwd.c cuda/cudnn_fft_causal_conv1d_bwd.c
copy_source cuda/cudnn_longfft_causal_conv1d.c cuda/cudnn_longfft_causal_conv1d.c
copy_source cuda/cudnn_legacy_fusedops.c cuda/cudnn_legacy_fusedops.c
for file in cudnn_b2b_causal_conv1d_gpu.c cudnn_b2b_causal_conv1d_official_abi.c \
    cudnn_b2b_causal_conv1d_cpu_oracle.c cudnn_rnn_tanh_f32_cuda.c \
    cudnn_rnn_tanh_f32_official_abi.c cudnn_rnn_tanh_f32_oracle.c \
    cudnn_rnn_tanh_f32_oracle.h cudnn_rnn_tanh_f32_oracle_test.c \
    cudnn_rnn_tanh_f32_test_data.h; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/cudnn_rnn_tanh_training_f32_cuda.c tests/cudnn_rnn_tanh_training_f32_cuda.c
copy_source cuda/tests/cudnn_rnn_dynamic_f32_cuda.c tests/cudnn_rnn_dynamic_f32_cuda.c
copy_source cuda/tests/cudnn_rnn_dynamic_f32_official_abi.c tests/cudnn_rnn_dynamic_f32_official_abi.c
copy_source cuda/tests/run_cudnn_b2b_causal_conv1d_gpu.sh \
    tests/run_cudnn_b2b_causal_conv1d_gpu.sh 755
copy_source cuda/tests/cudnn_fft_causal_conv1d_gpu.c tests/cudnn_fft_causal_conv1d_gpu.c
copy_source cuda/tests/cudnn_fft_causal_conv1d_official_abi.c tests/cudnn_fft_causal_conv1d_official_abi.c
copy_source cuda/tests/cudnn_fft_causal_conv1d_cpu_oracle.c tests/cudnn_fft_causal_conv1d_cpu_oracle.c
copy_source cuda/tests/run_cudnn_fft_causal_conv1d_gpu.sh tests/run_cudnn_fft_causal_conv1d_gpu.sh 755
copy_source cuda/tests/cudnn_fft_causal_conv1d_backward_gpu.c tests/cudnn_fft_causal_conv1d_backward_gpu.c
copy_source cuda/tests/cudnn_fft_causal_conv1d_backward_official_abi.c tests/cudnn_fft_causal_conv1d_backward_official_abi.c
copy_source cuda/tests/cudnn_fft_causal_conv1d_backward_cpu_oracle.c tests/cudnn_fft_causal_conv1d_backward_cpu_oracle.c
copy_source cuda/tests/cudnn_legacy_fusedops_bn_finalize_gpu.c tests/cudnn_legacy_fusedops_bn_finalize_gpu.c
copy_source cuda/tests/cudnn_legacy_fusedops_official_abi.c tests/cudnn_legacy_fusedops_official_abi.c
copy_source cuda/tests/cudnn_legacy_fusedops_bn_finalize_oracle.c tests/cudnn_legacy_fusedops_bn_finalize_oracle.c
copy_source cuda/tests/run_cudnn_fft_causal_conv1d_backward_gpu.sh tests/run_cudnn_fft_causal_conv1d_backward_gpu.sh 755
copy_source cuda/tests/cudnn_longfft_causal_conv1d_size_query.c tests/cudnn_longfft_causal_conv1d_size_query.c
copy_source cuda/tests/cudnn_longfft_causal_conv1d_gpu.c tests/cudnn_longfft_causal_conv1d_gpu.c
copy_source cuda/tests/cudnn_longfft_causal_conv1d_official_abi.c tests/cudnn_longfft_causal_conv1d_official_abi.c
copy_source cuda/tests/cudnn_long_fft_causal_conv1d_cpu_oracle.c tests/cudnn_long_fft_causal_conv1d_cpu_oracle.c
copy_source cuda/tests/compile_cudnn_longfft_causal_conv1d_official_abi.sh tests/compile_cudnn_longfft_causal_conv1d_official_abi.sh 755
copy_source cuda/tests/run_cudnn_long_fft_causal_conv1d_cpu_oracle.sh tests/run_cudnn_long_fft_causal_conv1d_cpu_oracle.sh 755
copy_source cuda/tests/run_cudnn_fft_causal_conv1d_backward_cpu_oracle.sh tests/run_cudnn_fft_causal_conv1d_backward_cpu_oracle.sh 755
copy_source cuda/tests/compile_cudnn_legacy_fusedops_official_abi.sh tests/compile_cudnn_legacy_fusedops_official_abi.sh 755
copy_source cuda/tests/run_cudnn_legacy_fusedops_bn_finalize_gpu.sh tests/run_cudnn_legacy_fusedops_bn_finalize_gpu.sh 755
copy_source cuda/tests/run_cudnn_legacy_fusedops_bn_finalize_oracle.sh tests/run_cudnn_legacy_fusedops_bn_finalize_oracle.sh 755
copy_source cuda/tests/run_cudnn_legacy_fusedops_static_fixtures.sh tests/run_cudnn_legacy_fusedops_static_fixtures.sh 755
copy_source cuda/tests/cudnn_gnn_agg_maxmin_cuda.c tests/cudnn_gnn_agg_maxmin_cuda.c
copy_source cuda/tests/cudnn_gnn_agg_maxmin_oracle.c tests/cudnn_gnn_agg_maxmin_oracle.c
copy_source cuda/tests/cudnn_gnn_agg_maxmin_official_abi.c tests/cudnn_gnn_agg_maxmin_official_abi.c
copy_source cuda/cudnn_ctc.c cuda/cudnn_ctc.c
copy_source cuda/tests/cudnn_ctc_gpu_regression.c tests/cudnn_ctc_gpu_regression.c
copy_source cuda/tests/cudnn_ctc_cpu_oracle.c tests/cudnn_ctc_cpu_oracle.c
copy_source cuda/tests/cudnn_ctc_official_abi.c tests/cudnn_ctc_official_abi.c
copy_source cuda/cudnn_subquadratic_ops.c cuda/cudnn_subquadratic_ops.c
copy_source cuda/tests/cudnn_causal_conv1d_gpu_regression.c tests/cudnn_causal_conv1d_gpu_regression.c
copy_source cuda/tests/cudnn_causal_conv1d_nwh_gpu_regression.c tests/cudnn_causal_conv1d_nwh_gpu_regression.c
copy_source cuda/tests/cudnn_causal_conv1d_nwh_cpu_oracle.c tests/cudnn_causal_conv1d_nwh_cpu_oracle.c
copy_source cuda/tests/cudnn_causal_conv1d_cpu_oracle.c tests/cudnn_causal_conv1d_cpu_oracle.c
copy_source cuda/tests/cudnn_causal_conv1d_official_abi.c tests/cudnn_causal_conv1d_official_abi.c
copy_source cuda/tests/cudnn_causal_conv1d_version_test.c tests/cudnn_causal_conv1d_version_test.c
copy_source cuda/tests/cudnn_seq_data.c tests/cudnn_seq_data.c
copy_source cuda/tests/cudnn_error_callback.c tests/cudnn_error_callback.c
copy_source cuda/tests/cudnn_transform_tensor.c tests/cudnn_transform_tensor.c
copy_source cuda/tests/cudnn_transform_tensor_ex.c tests/cudnn_transform_tensor_ex.c
copy_source cuda/tests/cudnn_derive_filter_regression.c tests/cudnn_derive_filter_regression.c
copy_source cuda/tests/cudnn_conv2d_backward_fft_gpu.c tests/cudnn_conv2d_backward_fft_gpu.c
copy_source cuda/tests/probes/cudnn_folded_conv_backward_data_probe.c tests/probes/cudnn_folded_conv_backward_data_probe.c
copy_source cuda/tests/probes/cudnn_folded_conv_backward_data_official_abi.c tests/probes/cudnn_folded_conv_backward_data_official_abi.c
copy_source cuda/tests/probes/cudnn_backward_data_polyphase_cpu_oracle.c tests/probes/cudnn_backward_data_polyphase_cpu_oracle.c
copy_source cuda/tests/probes/cudnn_backward_data_polyphase_cpu_oracle.py tests/probes/cudnn_backward_data_polyphase_cpu_oracle.py
copy_source cuda/tests/cudnn_im2col.c tests/cudnn_im2col.c
copy_source cuda/tests/cudnn_normalization.c tests/cudnn_normalization.c
copy_source cuda/tests/cudnn_lrn_reference.c tests/cudnn_lrn_reference.c
copy_source cuda/tests/cudnn_lrn_abi.c tests/cudnn_lrn_abi.c
copy_source cuda/tests/cudnn_reduce.c tests/cudnn_reduce.c
copy_source cuda/tests/cudnn_reduce_half_float.c tests/cudnn_reduce_half_float.c
copy_source cuda/tests/cudnn_dropout.c tests/cudnn_dropout.c
copy_source cuda/tests/cudnn_convolution_bias_activation.c tests/cudnn_convolution_bias_activation.c
copy_source cuda/runtime_api.c cuda/runtime_api.c
copy_source cuda/runtime_host_register.c cuda/runtime_host_register.c
copy_source cuda/runtime_memory_pool.c cuda/runtime_memory_pool.c
copy_source cuda/runtime_internal.h cuda/runtime_internal.h
copy_source cuda/va_guard.c cuda/va_guard.c
copy_source cuda/va_guard.h cuda/va_guard.h
copy_source cuda/tests/device_va_guard.c tests/device_va_guard.c
copy_source cuda/tests/device_max_allocation_size.c tests/device_max_allocation_size.c
copy_source cuda/tests/host_register.c tests/host_register.c
copy_source cuda/cudnn_api.c cuda/cudnn_api.c
copy_source cuda/cudnn_seq_data.c cuda/cudnn_seq_data.c
copy_source cuda/cudnn_transform_ex.c cuda/cudnn_transform_ex.c
copy_source cuda/cudnn_lrn.c cuda/cudnn_lrn.c
copy_source cuda/cudnn_divisive_normalization.c cuda/cudnn_divisive_normalization.c
copy_source cuda/tests/audit-cudnn-exports.py tests/audit-cudnn-exports.py
for file in cudnn_divnorm_cpu_oracle.c cudnn_divnorm_gpu.c check-cudnn-divnorm-gpu.py cudnn_divnorm_official_abi.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/compile_cudnn_divnorm_official_abi.sh tests/compile_cudnn_divnorm_official_abi.sh 755
copy_source cuda/cudnn_im2col.c cuda/cudnn_im2col.c
copy_source cuda/cudnn_normalization.c cuda/cudnn_normalization.c
copy_source cuda/cudnn_reduce.c cuda/cudnn_reduce.c
copy_source cuda/cudnn_reduce_internal.h cuda/cudnn_reduce_internal.h
copy_source cuda/cudnn_dropout.c cuda/cudnn_dropout.c
copy_source cuda/tests/cudnn_frontend.cpp tests/cudnn_frontend.cpp
copy_source cuda/tests/cudnn_norm_frontend.cpp tests/cudnn_norm_frontend.cpp
copy_source cuda/tests/cudnn_norm_backward_frontend.cpp tests/cudnn_norm_backward_frontend.cpp
copy_source cuda/tests/cudnn_test_float16.h tests/cudnn_test_float16.h
copy_source cuda/tests/numba_cuda.py tests/numba_cuda.py
copy_source cuda/tests/numba_jit.py tests/numba_jit.py
copy_source cuda/tests/nvvm_compile.c tests/nvvm_compile.c
copy_source cuda/tests/nvvm_vector.c tests/nvvm_vector.c
copy_source cuda/tests/driver_link.c tests/driver_link.c
copy_source cuda/driver_entrypoints.c cuda/driver_entrypoints.c
copy_source cuda/driver_copy3d.c cuda/driver_copy3d.c
copy_source cuda/tests/driver_proc_address.c tests/driver_proc_address.c
copy_source cuda/tests/driver_library.c tests/driver_library.c
copy_source cuda/tests/driver_module_introspection.c tests/driver_module_introspection.c
copy_source cuda/tests/driver_memset_16_32.c tests/driver_memset_16_32.c
copy_source cuda/tests/cuda_graph_memset_nodes.c tests/cuda_graph_memset_nodes.c
copy_source cuda/tests/runtime_library.c tests/runtime_library.c
copy_source cuda/tests/driver_copy3d.c tests/driver_copy3d.c
copy_source cuda/tests/driver_copy2d.c tests/driver_copy2d.c
for file in README.md device_globals_probe.ptx driver_device_globals.c runtime_device_globals.cu; do
    copy_source "cuda/tests/device_globals/$file" "tests/device_globals/$file"
done
for file in build_probe.sh build_driver_probe.sh; do
    copy_source "cuda/tests/device_globals/$file" "tests/device_globals/$file" 755
done
copy_source cuda/tests/driver_vmm.c tests/driver_vmm.c
copy_source cuda/tests/runtime_graph_dependencies.c tests/runtime_graph_dependencies.c
copy_source cuda/tests/device_reset.c tests/device_reset.c
copy_source cuda/tests/nvrtc_compile_run.c tests/nvrtc_compile_run.c
copy_source cuda/tests/nvrtc_extended_abi.c tests/nvrtc_extended_abi.c
copy_source cuda/tests/nvrtc_pch_artifact.c tests/nvrtc_pch_artifact.c
copy_source cuda/tests/nvrtc_flow_callback.c tests/nvrtc_flow_callback.c
copy_source cuda/tests/nvrtc_type_name.cpp tests/nvrtc_type_name.cpp
copy_source cuda/tests/numba_nvrtc.py tests/numba_nvrtc.py
copy_source cuda/tests/nvrtc_lto.c tests/nvrtc_lto.c
copy_source cuda/tests/nvjitlink_public.c tests/nvjitlink_public.c
copy_source cuda/tests/verify_jit_lto_sample.py tests/verify_jit_lto_sample.py
copy_source cuda/tests/clang_host_stub.cu tests/clang_host_stub.cu
copy_source cuda/tests/runtime_launch_config.c tests/runtime_launch_config.c
copy_source cuda/tests/legacy_argument_sizes.cu tests/legacy_argument_sizes.cu
copy_source cuda/kernels/legacy_argument_sizes.ptx cuda/kernels/legacy_argument_sizes.ptx
copy_source cuda/kernels/legacy_argument_sizes.sm_86.cubin cuda/kernels/legacy_argument_sizes.sm_86.cubin
copy_source cuda/kernels/legacy_argument_sizes.sm_86.nvfatbin cuda/kernels/legacy_argument_sizes.sm_86.nvfatbin
copy_source cuda/kernels/rebuild-legacy-argument-sizes.sh cuda/kernels/rebuild-legacy-argument-sizes.sh 755
copy_source cuda/tests/stream_events.cu tests/stream_events.cu
copy_source cuda/tests/cuda_graph.c tests/cuda_graph.c
copy_source cuda/tests/stream_capture_dependencies_cpu.c tests/stream_capture_dependencies_cpu.c
copy_source cuda/tests/stream_capture_to_graph_cpu.c tests/stream_capture_to_graph_cpu.c
copy_source cuda/tests/stream_capture_to_graph_rtx.c tests/stream_capture_to_graph_rtx.c
copy_source cuda/tests/stream_capture_dependencies_resolver.c tests/stream_capture_dependencies_resolver.c
copy_source cuda/tests/stream_capture_dependencies_subset_abi.c tests/stream_capture_dependencies_subset_abi.c
copy_source cuda/tests/stream_capture_dependencies_official_abi.c tests/stream_capture_dependencies_official_abi.c
copy_source cuda/tests/cuda_graph_clone.c tests/cuda_graph_clone.c
copy_source cuda/tests/cuda_graph_child.c tests/cuda_graph_child.c
copy_source cuda/tests/cuda_graph_mutation.c tests/cuda_graph_mutation.c
copy_source cuda/tests/cuda_graph_node_set_params.c tests/cuda_graph_node_set_params.c
copy_source cuda/tests/cuda_graph_exec_kernel_params.c tests/cuda_graph_exec_kernel_params.c
copy_source cuda/tests/cuda_graph_kernel_node_params_gpu.c tests/cuda_graph_kernel_node_params_gpu.c
copy_source cuda/tests/cuda_graph_kernel_node_params_runtime_gpu.cpp tests/cuda_graph_kernel_node_params_runtime_gpu.cpp
copy_source cuda/tests/cuda_graph_kernel_node_params_runtime_host.c tests/cuda_graph_kernel_node_params_runtime_host.c
copy_source cuda/tests/cuda_graph_runtime_kernel_node_params_official_abi.c tests/cuda_graph_runtime_kernel_node_params_official_abi.c
copy_source cuda/tests/cuda_graph_exec_event_setters.c tests/cuda_graph_exec_event_setters.c
copy_source cuda/tests/cuda_graph_node_enabled.c tests/cuda_graph_node_enabled.c
copy_source cuda/tests/cuda_graph_exec_kernel_params_abi.c tests/cuda_graph_exec_kernel_params_abi.c
copy_source cuda/tests/cuda_graph_exec_event_setters_abi.c tests/cuda_graph_exec_event_setters_abi.c
copy_source cuda/tests/cuda_graph_node_params_abi.c tests/cuda_graph_node_params_abi.c
copy_source cuda/tests/graph_dot.c tests/graph_dot.c
for file in CMakeLists.txt README.md c10_cuda_smoke.cpp pytorch-v2.8.0-darwin.patch; do
    copy_source "cuda/tests/pytorch-c10/$file" "tests/pytorch-c10/$file"
done
for file in README.md device_image_probe.c hardshrink_smoke.cpp hardshrink_backward_smoke.cpp \
    jiterator_smoke.cpp lazy-nvrtc-darwin.patch verify-jiterator.py select-generated-ops.py; do
    copy_source "cuda/tests/pytorch-aten/$file" "tests/pytorch-aten/$file"
done
for script in build-kernel.sh build-host-slice.sh build-jiterator.sh; do
    copy_source "cuda/tests/pytorch-aten/$script" "tests/pytorch-aten/$script" 755
done
for file in README.md CMakeLists.txt link_probe.cpp vector_add.cu stage-toolkit.py \
    nvk-cuda-toolkit.cmake nvk-clang-cuda-rules.cmake pytorch_python_smoke.py \
    pytorch_batchnorm_training.py \
    cmake-4.5.1-darwin-cuda.patch pytorch-v2.8.0-darwin-cuda.patch \
    pytorch_tensorbase_abi_probe.cu cutlass-ad7b2f5-darwin-libcxx.patch \
    pytorch-v2.8.0-nvk-sm86-only.patch pytorch-v2.8.0-nvk-bf16-batchnorm.patch; do
    copy_source "cuda/tests/pytorch-toolchain/$file" "tests/pytorch-toolchain/$file"
done
copy_source cuda/tests/pytorch-toolchain/run-probe.sh tests/pytorch-toolchain/run-probe.sh 755
copy_source cuda/cuda_graph.c cuda/cuda_graph.c
copy_source cuda/cuda_graph_internal.h cuda/cuda_graph_internal.h
copy_source cuda/cuda_launch_params_internal.h cuda/cuda_launch_params_internal.h
copy_source cuda/stream_capture_dependencies_internal.h cuda/stream_capture_dependencies_internal.h
copy_source cuda/cuda_user_object.c cuda/cuda_user_object.c
copy_source cuda/cuda_user_object.h cuda/cuda_user_object.h
copy_source cuda/runtime_user_object.c cuda/runtime_user_object.c
copy_source cuda/context_local_storage.c cuda/context_local_storage.c
copy_source cuda/context_local_storage.h cuda/context_local_storage.h
copy_source cuda/driver_state_lock.c cuda/driver_state_lock.c
copy_source cuda/driver_state_lock.h cuda/driver_state_lock.h
copy_source cuda/context_thread_state.c cuda/context_thread_state.c
copy_source cuda/context_thread_state.h cuda/context_thread_state.h
copy_source cuda/stream_metadata_ids.h cuda/stream_metadata_ids.h
copy_source cuda/init_coordinator.h cuda/init_coordinator.h
copy_source cuda/tests/cuda_user_object_host.c tests/cuda_user_object_host.c
copy_source cuda/tests/cuda_graph_user_object_host.c tests/cuda_graph_user_object_host.c
copy_source cuda/tests/cuda_graph_packed_extra_official_abi.c tests/cuda_graph_packed_extra_official_abi.c
copy_source cuda/tests/cuda_graph_kernel_node_params_official_abi.c tests/cuda_graph_kernel_node_params_official_abi.c
copy_source cuda/tests/cuda_graph_add_kernel_runtime_host.c tests/cuda_graph_add_kernel_runtime_host.c
copy_source cuda/tests/cuda_user_object_abi.c tests/cuda_user_object_abi.c
copy_source cuda/tests/cuda_user_object_runtime_abi.c tests/cuda_user_object_runtime_abi.c
copy_source cuda/tests/cuda_user_object_runtime_local_abi.cpp tests/cuda_user_object_runtime_local_abi.cpp
copy_source cuda/tests/context_local_storage_cpu.c tests/context_local_storage_cpu.c
copy_source cuda/tests/cuda_profiler_control.c tests/cuda_profiler_control.c
copy_source cuda/tests/cuda_kernel_trace_gpu.c tests/cuda_kernel_trace_gpu.c
copy_source cuda/tests/cupti_runtime_driver_join_gpu.c tests/cupti_runtime_driver_join_gpu.c
copy_source cuda/tests/cupti_activity_abi.c tests/cupti_activity_abi.c
for source in calibrated_clock.c calibrated_clock.h kernel_trace_queue.c kernel_trace_queue.h \
    kernel_trace_record.h trace_correlation.c trace_correlation.h cupti_activity_bridge.h \
    cupti_activity_scope_abi.h cupti_activity_scope_bridge.c; do
    copy_source "cuda/$source" "cuda/$source"
done
for source in activity_transport activity_api_scope activity_cuda_bridge trace_activity_adapter; do
    copy_source "cuda/cupti/$source.c" "cuda/cupti/$source.c"
    copy_source "cuda/cupti/$source.h" "cuda/cupti/$source.h"
done
copy_source cuda/cupti/public_cupti_exports.list cuda/cupti/public_cupti_exports.list
copy_source cuda/tests/cuda_device_discovery_threads.c tests/cuda_device_discovery_threads.c
copy_source cuda/tests/cuda_host_function.c tests/cuda_host_function.c
copy_source cuda/tests/cuda_multihost_graph.c tests/cuda_multihost_graph.c
copy_source cuda/tests/generic_address_spaces.c tests/generic_address_spaces.c
copy_source cuda/tests/init_coordinator_host.c tests/init_coordinator_host.c
copy_source cuda/tests/run_init_coordinator_host.sh tests/run_init_coordinator_host.sh 755
copy_source cuda/tests/context_thread_state_host.c tests/context_thread_state_host.c
copy_source cuda/tests/runtime_context_destroyed_error_host.c tests/runtime_context_destroyed_error_host.c
copy_source cuda/tests/run_context_thread_state_host.sh tests/run_context_thread_state_host.sh 755
copy_source cuda/tests/stream_metadata_ids_cpu.c tests/stream_metadata_ids_cpu.c
copy_source cuda/tests/stream_metadata_local_driver_abi.c tests/stream_metadata_local_driver_abi.c
copy_source cuda/tests/stream_metadata_local_runtime_abi.c tests/stream_metadata_local_runtime_abi.c
copy_source cuda/tests/stream_metadata_cuda129_typedefs.c tests/stream_metadata_cuda129_typedefs.c
copy_source cuda/tests/run_stream_metadata_cpu.sh tests/run_stream_metadata_cpu.sh 755
copy_source cuda/tests/stream_metadata_identity_gpu.c tests/stream_metadata_identity_gpu.c
copy_source cuda/tests/library_streams.c tests/library_streams.c
copy_source cuda/tests/async_memory.cu tests/async_memory.cu
copy_source cuda/tests/memory_pools.c tests/memory_pools.c
copy_source cuda/tests/graph_memory.c tests/graph_memory.c
copy_source cuda/tests/fft.c tests/fft.c
copy_source cuda/tests/fft_double.c tests/fft_double.c
copy_source cuda/tests/fft_plan_many.c tests/fft_plan_many.c
copy_source cuda/tests/fft_xt_workarea.c tests/fft_xt_workarea.c
copy_source cuda/tests/cufft_library_metadata.c tests/cufft_library_metadata.c
copy_source cuda/cufft_rank3_internal.c cuda/cufft_rank3_internal.c
copy_source cuda/cufft_rank3_internal.h cuda/cufft_rank3_internal.h
copy_source cuda/cufft_estimate_internal.c cuda/cufft_estimate_internal.c
copy_source cuda/cufft_estimate_internal.h cuda/cufft_estimate_internal.h
copy_source cuda/tests/cufft_rank3_cpu.c tests/cufft_rank3_cpu.c
copy_source cuda/tests/cufft_estimate_cpu.c tests/cufft_estimate_cpu.c
copy_source cuda/tests/cufft_plan3d_abi.c tests/cufft_plan3d_abi.c
copy_source cuda/tests/cufft_plan3d_c2c_gpu.c tests/cufft_plan3d_c2c_gpu.c
copy_source cuda/tests/cufft_plan3d_z2z_gpu.c tests/cufft_plan3d_z2z_gpu.c
copy_source cuda/tests/cufft_plan3d_real_gpu.c tests/cufft_plan3d_real_gpu.c
copy_source cuda/tests/cufft_rank3_real_cpu.c tests/cufft_rank3_real_cpu.c
copy_source cuda/tests/cufft_plan3d_real64_gpu.c tests/cufft_plan3d_real64_gpu.c
copy_source cuda/tests/cufft_plan3d_padded_gpu.c tests/cufft_plan3d_padded_gpu.c
copy_source cuda/tests/cufft_embedded_complex_gpu.c tests/cufft_embedded_complex_gpu.c
copy_source cuda/tests/cufft_rank3_real64_cpu.c tests/cufft_rank3_real64_cpu.c
copy_source cuda/tests/cufft_rank3_real64_abi.c tests/cufft_rank3_real64_abi.c
copy_source cuda/tests/cufft_plan_many64_abi.c tests/cufft_plan_many64_abi.c
copy_source cuda/tests/cufft_plan_many64_gpu.c tests/cufft_plan_many64_gpu.c
copy_source cuda/tests/cudnn_op_tensor.c tests/cudnn_op_tensor.c
copy_source cuda/tests/cudnn_tensor_utilities.c tests/cudnn_tensor_utilities.c
copy_source cuda/tests/cusparse_spmv.c tests/cusparse_spmv.c
copy_source cuda/tests/cusparse_spmm.c tests/cusparse_spmm.c
copy_source cuda/tests/cusparse_coo.c tests/cusparse_coo.c
copy_source cuda/tests/cusparse_spsv.c tests/cusparse_spsv.c
copy_source cuda/tests/cusparse_spgemm.c tests/cusparse_spgemm.c
copy_source cuda/tests/cusparse_test_util.h tests/cusparse_test_util.h
copy_source cuda/cusparse_api.c cuda/cusparse_api.c
copy_source cuda/cusparse_internal.h cuda/cusparse_internal.h
copy_source cuda/cusparse_legacy.c cuda/cusparse_legacy.c
copy_source cuda/cusparse_bsrmm.c cuda/cusparse_bsrmm.c
copy_source cuda/cusparse_bsrsv2.c cuda/cusparse_bsrsv2.c
copy_source cuda/cusparse_bsrsm2.c cuda/cusparse_bsrsm2.c
copy_source cuda/cusparse_legacy_sort.c cuda/cusparse_legacy_sort.c
copy_source cuda/tests/cusparse_legacy_sort_gpu.c tests/cusparse_legacy_sort_gpu.c
copy_source cuda/cusparse_spsm.c cuda/cusparse_spsm.c
for file in cusparse_legacy_csr_sort_gpu.c cusparse_legacy_csr_sort_official_abi.c \
    cusparse_legacy_csr_sort_cpu.c cusparse_spsm_gpu.c cusparse_spsm_oracle.c \
    cusparse_spsm_oracle.h cusparse_spsm_oracle_test.c cusparse_spsm_official_abi.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/cusparse_legacy_sort_cpu.c tests/cusparse_legacy_sort_cpu.c
copy_source cuda/tests/cusparse_legacy_sort_official_abi.c tests/cusparse_legacy_sort_official_abi.c
copy_source cuda/tests/cusparse_legacy_gpu.c tests/cusparse_legacy_gpu.c
copy_source cuda/tests/cusparse_csrgeam2_gpu.c tests/cusparse_csrgeam2_gpu.c
copy_source cuda/tests/cusparse_csrgeam2_official_abi.c tests/cusparse_csrgeam2_official_abi.c
copy_source cuda/tests/cusparse_csrgeam2_oracle.c tests/cusparse_csrgeam2_oracle.c
copy_source cuda/tests/cusparse_csrgeam2_oracle.h tests/cusparse_csrgeam2_oracle.h
copy_source cuda/tests/cusparse_csrgeam2_oracle_test.c tests/cusparse_csrgeam2_oracle_test.c
copy_source cuda/tests/run_cusparse_csrgeam2_static_fixtures.sh tests/run_cusparse_csrgeam2_static_fixtures.sh 755
copy_source cuda/tests/cusparse_bsrmm_gpu.c tests/cusparse_bsrmm_gpu.c
copy_source cuda/tests/cusparse_bsrmm_official_abi.c tests/cusparse_bsrmm_official_abi.c
copy_source cuda/tests/cusparse_bsrmm_oracle.c tests/cusparse_bsrmm_oracle.c
copy_source cuda/tests/cusparse_bsrmm_oracle.h tests/cusparse_bsrmm_oracle.h
copy_source cuda/tests/cusparse_bsrmm_oracle_test.c tests/cusparse_bsrmm_oracle_test.c
copy_source cuda/tests/cusparse_bsrsv2_gpu.c tests/cusparse_bsrsv2_gpu.c
copy_source cuda/tests/cusparse_bsrsv2_complex_gpu.c tests/cusparse_bsrsv2_complex_gpu.c
copy_source cuda/tests/cusparse_bsrsm2_gpu.c tests/cusparse_bsrsm2_gpu.c
copy_source cuda/tests/cusparse_bsrsm2_official_abi.c tests/cusparse_bsrsm2_official_abi.c
copy_source cuda/tests/cusparse_bsrsm2_oracle.py tests/cusparse_bsrsm2_oracle.py
copy_source cuda/tests/cusparse_bsrsv2_complex_oracle.py tests/cusparse_bsrsv2_complex_oracle.py 755
copy_source cuda/tests/cusparse_bsrsv2_official_abi.c tests/cusparse_bsrsv2_official_abi.c
copy_source cuda/tests/cusparse_bsrsv2_oracle.c tests/cusparse_bsrsv2_oracle.c
copy_source cuda/tests/cusparse_bsrsv2_oracle.h tests/cusparse_bsrsv2_oracle.h
copy_source cuda/tests/cusparse_bsrsv2_oracle_test.c tests/cusparse_bsrsv2_oracle_test.c
copy_source cuda/tests/run_cusparse_bsrsv2_static_fixtures.sh tests/run_cusparse_bsrsv2_static_fixtures.sh 755
copy_source cuda/tests/cusparse_legacy_descriptor_cpu.c tests/cusparse_legacy_descriptor_cpu.c
copy_source cuda/tests/cusparse_legacy_official_abi.c tests/cusparse_legacy_official_abi.c
copy_source cuda/cusparse_sddmm.c cuda/cusparse_sddmm.c
copy_source cuda/tests/cusparse_sddmm_gpu.c tests/cusparse_sddmm_gpu.c
copy_source cuda/tests/cusparse_sddmm_oracle.c tests/cusparse_sddmm_oracle.c
copy_source cuda/tests/cusparse_sddmm_oracle.h tests/cusparse_sddmm_oracle.h
copy_source cuda/tests/cusparse_sddmm_oracle_test.c tests/cusparse_sddmm_oracle_test.c
copy_source cuda/tests/cusparse_sddmm_official_abi.c tests/cusparse_sddmm_official_abi.c
copy_source cuda/tests/cusolver_cholesky.c tests/cusolver_cholesky.c
for file in cusolver_cholesky_batched_gpu.c cusolver_cholesky_batched_official_abi.c \
    cusolver_cholesky_batched_oracle.c cusolver_cholesky_batched_oracle.h \
    cusolver_cholesky_batched_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
for file in cusolver_complex_cholesky_gpu.c cusolver_complex_cholesky_official_abi.c \
    cusolver_complex_cholesky_oracle.c cusolver_complex_cholesky_oracle.h \
    cusolver_complex_cholesky_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/run_cusolver_complex_cholesky_static_fixtures.sh \
    tests/run_cusolver_complex_cholesky_static_fixtures.sh 755
copy_source cuda/tests/cusolver_potri.c tests/cusolver_potri.c
copy_source cuda/tests/cusolver_lu.c tests/cusolver_lu.c
copy_source cuda/tests/cusolver_complex_lu_gpu.c tests/cusolver_complex_lu_gpu.c
copy_source cuda/tests/cusolver_complex_lu_official_abi.c tests/cusolver_complex_lu_official_abi.c
copy_source cuda/tests/cusolver_complex_lu_oracle.c tests/cusolver_complex_lu_oracle.c
copy_source cuda/tests/cusolver_complex_lu_oracle.h tests/cusolver_complex_lu_oracle.h
copy_source cuda/tests/cusolver_complex_lu_oracle_test.c tests/cusolver_complex_lu_oracle_test.c
for file in cusolver_eigen_gpu.c cusolver_eigen_official_abi.c \
    cusolver_syevj_gpu.c cusolver_syevj_official_abi.c cusolver_syevj_oracle_test.py \
    cusolver_eigen_oracle.c cusolver_eigen_oracle.h \
    cusolver_eigen_oracle_test.c cusolver_eigen_fixture.h; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/run_cusolver_eigen_static_fixtures.sh \
    tests/run_cusolver_eigen_static_fixtures.sh 755
for file in cusolver_complex_gesvd_gpu.c cusolver_complex_gesvd_official_abi.c \
    cusolver_complex_gesvd_oracle.py; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/run_cusolver_complex_gesvd_static_fixtures.sh \
    tests/run_cusolver_complex_gesvd_static_fixtures.sh 755
for file in cusolver_gesvda_gpu.c cusolver_gesvda_official_abi.c \
    cusolver_gesvda_oracle.c cusolver_gesvda_oracle.h \
    cusolver_gesvda_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/run_cusolver_gesvda_static_fixtures.sh \
    tests/run_cusolver_gesvda_static_fixtures.sh 755
copy_source cuda/tests/cusolver_sytrs_gpu.c tests/cusolver_sytrs_gpu.c
copy_source cuda/tests/cusolver_gesvdj_gpu.c tests/cusolver_gesvdj_gpu.c
copy_source cuda/tests/cusolver_gesvdj_official_abi.c tests/cusolver_gesvdj_official_abi.c
copy_source cuda/tests/cusolver_gesvdj_oracle_test.py tests/cusolver_gesvdj_oracle_test.py
copy_source cuda/tests/run_cusolver_gesvdj_static_fixtures.sh tests/run_cusolver_gesvdj_static_fixtures.sh 755
copy_source cuda/tests/cusolver_sytrf_cpu_test.c tests/cusolver_sytrf_cpu_test.c
copy_source cuda/tests/cusolver_sytrf_kernel_oracle.cpp tests/cusolver_sytrf_kernel_oracle.cpp
copy_source cuda/tests/cusolver_sytrf_abi_fixture.c tests/cusolver_sytrf_abi_fixture.c
copy_source cuda/tests/cusolver_qr.c tests/cusolver_qr.c
for file in cusolver_xgeqrf_generic_gpu.c cusolver_xgeqrf_generic_official_abi.c \
    cusolver_xgeqrf_generic_oracle.c cusolver_xgeqrf_generic_oracle.h \
    cusolver_xgeqrf_generic_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
for file in cusolver_complex_geqrf_gpu.c cusolver_complex_geqrf_official_abi.c \
    cusolver_complex_geqrf_oracle.c cusolver_complex_geqrf_oracle.h \
    cusolver_complex_geqrf_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/run_cusolver_complex_geqrf_static_fixtures.sh \
    tests/run_cusolver_complex_geqrf_static_fixtures.sh 755
copy_source cuda/tests/cusolver_gesvd_gpu.c tests/cusolver_gesvd_gpu.c
copy_source cuda/tests/cusolver_gesvd_official_abi.c tests/cusolver_gesvd_official_abi.c
copy_source cuda/tests/cusolver_gesvd_oracle.py tests/cusolver_gesvd_oracle.py 755
copy_source cuda/tests/run_cusolver_gesvd_static_fixtures.sh \
    tests/run_cusolver_gesvd_static_fixtures.sh 755
for file in cusolver_complex_unmqr_gpu.c cusolver_complex_unmqr_official_abi.c \
    cusolver_complex_unmqr_oracle.c cusolver_complex_unmqr_oracle.h \
    cusolver_complex_unmqr_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/cusolver_complex_ungqr_gpu.c tests/cusolver_complex_ungqr_gpu.c
copy_source cuda/tests/cusolver_complex_ungqr_official_abi.c tests/cusolver_complex_ungqr_official_abi.c
copy_source cuda/tests/cusolver_complex_ungqr_oracle.c tests/cusolver_complex_ungqr_oracle.c
copy_source cuda/tests/cusolver_complex_ungqr_oracle.h tests/cusolver_complex_ungqr_oracle.h
copy_source cuda/tests/cusolver_complex_ungqr_oracle_test.c tests/cusolver_complex_ungqr_oracle_test.c
copy_source cuda/tests/run_cusolver_complex_ungqr_static_fixtures.sh tests/run_cusolver_complex_ungqr_static_fixtures.sh 755
copy_source cuda/tests/cusolver_orgqr.c tests/cusolver_orgqr.c
copy_source cuda/tests/cusolver_ormqr.c tests/cusolver_ormqr.c
copy_source cuda/cusolver_api.c cuda/cusolver_api.c
copy_source cuda/cusolver_gesvdj_impl.inc cuda/cusolver_gesvdj_impl.inc
copy_source cuda/tests/clang_host_compat.h tests/clang_host_compat.h
copy_source cuda/tests/make_nvfatbin.c tests/make_nvfatbin.c
copy_source cuda/tests/make_module_fatbin.c tests/make_module_fatbin.c
copy_source cuda/tests/module_fatbin_gpu.c tests/module_fatbin_gpu.c
copy_source cuda/tests/cuda_jit_flags_gpu.c tests/cuda_jit_flags_gpu.c
copy_source cuda/tests/driver_link_max_registers_gpu.c tests/driver_link_max_registers_gpu.c

for component in README.md gemm.cu gemm_abi.h gemm.ptx gemm.sm_86.cubin \
    gemm_device_helpers.h gemm_type_codes.h gemm_batched_ptrarray.cu \
    gemm_batched_ptrarray_abi.h gemm_batched_ptrarray.ptx \
    gemm_batched_ptrarray.sm_86.cubin; do
    copy_source "cuda/kernels/cublaslt/$component" "cuda/kernels/cublaslt/$component"
done
for component in build_ptx.sh build_cubin.sh rebuild.sh build_ptrarray_ptx.sh \
    build_ptrarray_cubin.sh rebuild_ptrarray.sh verify_cubin.py; do
    copy_source "cuda/kernels/cublaslt/$component" "cuda/kernels/cublaslt/$component" 755
done

for file in trsm_typed.cu trsm_typed_abi.h trsm_typed.ptx trsm_typed.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$file" "cuda/kernels/cublas/$file"
done
copy_source cuda/kernels/cublas/build_trsm_typed.sh cuda/kernels/cublas/build_trsm_typed.sh 755
for file in lu_batched.cu lu_batched_abi.h lu_batched.ptx lu_batched.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$file" "cuda/kernels/cublas/$file"
done
copy_source cuda/kernels/cublas/rebuild_lu_batched.sh cuda/kernels/cublas/rebuild_lu_batched.sh 755
for component in README.md strsm_batched_abi.h strsm_batched.cu \
    strsm_batched.ptx strsm_batched.sm_86.cubin vectors.cu vectors_abi.h \
    vectors.ptx vectors.sm_86.cubin vectors_double.cu vectors_double_abi.h \
    vectors_double.ptx vectors_double.sm_86.cubin reductions.cu reductions_abi.h \
    reductions.ptx reductions.sm_86.cubin gemm_double.cu gemm_double_abi.h \
    gemm_double.ptx gemm_double.sm_86.cubin gemm_complex.cu gemm_complex_abi.h \
    gemm_complex.ptx gemm_complex.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$component" "cuda/kernels/cublas/$component"
done
for component in build_strsm_ptx.sh build_strsm_cubin.sh rebuild_strsm.sh build_vectors.sh build_vectors_double.sh build_reductions.sh build_gemm_double.sh build_gemm_complex.sh; do
    copy_source "cuda/kernels/cublas/$component" "cuda/kernels/cublas/$component" 755
done
for component in geqrf_batched_abi.h geqrf_batched.cu geqrf_batched.ptx geqrf_batched.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$component" "cuda/kernels/cublas/$component"
done
copy_source cuda/kernels/cublas/rebuild_geqrf_batched.sh \
    cuda/kernels/cublas/rebuild_geqrf_batched.sh 755
for component in gels_batched_abi.h gels_batched.cu gels_batched.ptx gels_batched.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$component" "cuda/kernels/cublas/$component"
done
copy_source cuda/kernels/cublas/rebuild_gels_batched.sh \
    cuda/kernels/cublas/rebuild_gels_batched.sh 755

copy_source cuda/kernels/README.md cuda/kernels/README.md
copy_source cuda/kernels/ptxjit.c cuda/kernels/ptxjit.c
copy_source cuda/cubin_elf.h cuda/cubin_elf.h
copy_source cuda/device_target.h cuda/device_target.h
for file in reductions_double_abi.h reductions_double.cu reductions_double.ptx reductions_double.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$file" "cuda/kernels/cublas/$file"
done
copy_source cuda/kernels/cublas/build_reductions_double.sh \
    cuda/kernels/cublas/build_reductions_double.sh 755
for file in reductions_complex_abi.h reductions_complex.cu reductions_complex.ptx reductions_complex.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$file" "cuda/kernels/cublas/$file"
done
copy_source cuda/kernels/cublas/build_reductions_complex.sh \
    cuda/kernels/cublas/build_reductions_complex.sh 755
for file in gemv_complex_abi.h gemv_complex.cu gemv_complex.ptx gemv_complex.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$file" "cuda/kernels/cublas/$file"
done
copy_source cuda/kernels/cublas/build_gemv_complex.sh cuda/kernels/cublas/build_gemv_complex.sh 755
copy_source cuda/nvrtc_api.c cuda/nvrtc_api.c
copy_source cuda/nvrtc_transport.c cuda/nvrtc_transport.c
copy_source cuda/nvrtc_compile_internal.h cuda/nvrtc_compile_internal.h
copy_source cuda/nvrtc_wire.h cuda/nvrtc_wire.h
copy_source cuda/kernels/nvrtc_compile.c cuda/kernels/nvrtc_compile.c
copy_source cuda/kernels/nvrtc_vendor.c cuda/kernels/nvrtc_vendor.c
copy_source cuda/kernels/nvrtc_vendor.h cuda/kernels/nvrtc_vendor.h
copy_source cuda/nvjitlink_api.c cuda/nvjitlink_api.c
copy_source cuda/nvjitlink_transport.c cuda/nvjitlink_transport.c
copy_source cuda/nvjitlink_internal.h cuda/nvjitlink_internal.h
copy_source cuda/nvjitlink_wire.h cuda/nvjitlink_wire.h
copy_source cuda/kernels/nvjitlink_worker.c cuda/kernels/nvjitlink_worker.c
copy_source cuda/kernels/nvvm_locale.c cuda/kernels/nvvm_locale.c
copy_source cuda/kernels/nvvm_locale.h cuda/kernels/nvvm_locale.h
copy_source cuda/kernels/cache-nvrtc.py bin/cache-nvrtc 755
copy_source cuda/kernels/cache-nvjitlink.sh bin/cache-nvjitlink 755
copy_source cuda/numba-cuda-python bin/numba-cuda-python 755
[[ -x $package_root/bin/numba-cuda-python ]] || fail 'Numba runner is not executable'
copy_source cuda/kernels/rebuild-fixture-nvjitlink.sh cuda/kernels/rebuild-fixture-nvjitlink.sh 755
copy_source cuda/kernels/vector_add.cu cuda/kernels/vector_add.cu
copy_source cuda/kernels/vector_add.ptx cuda/kernels/vector_add.ptx
copy_source cuda/kernels/vector_add.clang.ptx cuda/kernels/vector_add.clang.ptx
copy_source cuda/kernels/cusparse/bsrmm_expand.cu cuda/kernels/cusparse/bsrmm_expand.cu
copy_source cuda/kernels/cusparse/bsr_product_abi.h cuda/kernels/cusparse/bsr_product_abi.h
copy_source cuda/kernels/cusparse/bsrmm_expand.sm_86.ptx cuda/kernels/cusparse/bsrmm_expand.sm_86.ptx
copy_source cuda/kernels/cusparse/bsrmm_expand.sm_86.cubin cuda/kernels/cusparse/bsrmm_expand.sm_86.cubin
copy_source cuda/kernels/cusparse/rebuild-bsrmm.sh cuda/kernels/cusparse/rebuild-bsrmm.sh 755
copy_source cuda/kernels/cusparse/bsrsv2.cu cuda/kernels/cusparse/bsrsv2.cu
copy_source cuda/kernels/cusparse/bsrsv2_abi.h cuda/kernels/cusparse/bsrsv2_abi.h
copy_source cuda/kernels/cusparse/bsrsv2.ptx cuda/kernels/cusparse/bsrsv2.ptx
copy_source cuda/kernels/cusparse/bsrsv2.sm_86.cubin cuda/kernels/cusparse/bsrsv2.sm_86.cubin
copy_source cuda/kernels/cusparse/rebuild-bsrsv2.sh cuda/kernels/cusparse/rebuild-bsrsv2.sh 755
copy_source cuda/kernels/cusparse/bsrsv2_complex.cu cuda/kernels/cusparse/bsrsv2_complex.cu
copy_source cuda/kernels/cusparse/bsrsv2_complex_abi.h cuda/kernels/cusparse/bsrsv2_complex_abi.h
copy_source cuda/kernels/cusparse/bsrsv2_complex.ptx cuda/kernels/cusparse/bsrsv2_complex.ptx
copy_source cuda/kernels/cusparse/bsrsv2_complex.sm_86.cubin cuda/kernels/cusparse/bsrsv2_complex.sm_86.cubin
copy_source cuda/kernels/cusparse/rebuild-bsrsv2-complex.sh cuda/kernels/cusparse/rebuild-bsrsv2-complex.sh 755
copy_source cuda/kernels/cusparse/bsrsm2.cu cuda/kernels/cusparse/bsrsm2.cu
copy_source cuda/kernels/cusparse/bsrsm2_abi.h cuda/kernels/cusparse/bsrsm2_abi.h
copy_source cuda/kernels/cusparse/bsrsm2.ptx cuda/kernels/cusparse/bsrsm2.ptx
copy_source cuda/kernels/cusparse/bsrsm2.sm_86.cubin cuda/kernels/cusparse/bsrsm2.sm_86.cubin
copy_source cuda/kernels/cusparse/rebuild-bsrsm2.sh cuda/kernels/cusparse/rebuild-bsrsm2.sh 755
copy_source cuda/kernels/compile-cu-sm86-ptx.sh cuda/kernels/compile-cu-sm86-ptx.sh 755
copy_source cuda/kernels/build-cu-app.sh cuda/kernels/build-cu-app.sh 755
copy_source cuda/kernels/vector_add.sm_86.cubin cuda/kernels/vector_add.sm_86.cubin
copy_source cuda/kernels/vector_add.sm_89.cubin cuda/kernels/vector_add.sm_89.cubin
copy_source cuda/kernels/generic_address_spaces.ptx cuda/kernels/generic_address_spaces.ptx
copy_source cuda/kernels/generic_address_spaces.sm_86.cubin cuda/kernels/generic_address_spaces.sm_86.cubin
copy_source cuda/kernels/vector_add.sm_86.nvfatbin cuda/kernels/vector_add.sm_86.nvfatbin
copy_source cuda/kernels/macuda/LICENSE licenses/macuda/LICENSE
copy_source cuda/kernels/macuda/README.md cuda/kernels/macuda/README.md
copy_source cuda/kernels/macuda/gemm.sm_86.cubin cuda/kernels/macuda/gemm.sm_86.cubin
copy_source cuda/kernels/macuda/tinyblas_gemm_f32.cu cuda/kernels/macuda/tinyblas_gemm_f32.cu
copy_source cuda/kernels/cudnn/README.md cuda/kernels/cudnn/README.md
copy_source cuda/kernels/cudnn/build_cubin.sh cuda/kernels/cudnn/build_cubin.sh 755
copy_source cuda/kernels/cudnn/build_ptx.sh cuda/kernels/cudnn/build_ptx.sh 755
copy_source cuda/kernels/cudnn/conv2d_f32.cu cuda/kernels/cudnn/conv2d_f32.cu
copy_source cuda/kernels/cudnn/conv2d_f32.ptx cuda/kernels/cudnn/conv2d_f32.ptx
copy_source cuda/kernels/cudnn/conv2d_f32.sm_86.cubin cuda/kernels/cudnn/conv2d_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/conv2d_f32_abi.h cuda/kernels/cudnn/conv2d_f32_abi.h
copy_source cuda/kernels/cudnn/conv2d_device.h cuda/kernels/cudnn/conv2d_device.h
copy_source cuda/kernels/cudnn/conv2d_backward_f32.cu cuda/kernels/cudnn/conv2d_backward_f32.cu
copy_source cuda/kernels/cudnn/conv2d_backward_f32.ptx cuda/kernels/cudnn/conv2d_backward_f32.ptx
copy_source cuda/kernels/cudnn/conv2d_backward_f32.sm_86.cubin cuda/kernels/cudnn/conv2d_backward_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/conv2d_backward_fft_f32.cu cuda/kernels/cudnn/conv2d_backward_fft_f32.cu
copy_source cuda/kernels/cudnn/conv2d_backward_fft_f32_abi.h cuda/kernels/cudnn/conv2d_backward_fft_f32_abi.h
copy_source cuda/kernels/cudnn/conv2d_backward_fft_f32.ptx cuda/kernels/cudnn/conv2d_backward_fft_f32.ptx
copy_source cuda/kernels/cudnn/conv2d_backward_fft_f32.sm_86.cubin cuda/kernels/cudnn/conv2d_backward_fft_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/rebuild-conv2d-backward-fft-f32.sh cuda/kernels/cudnn/rebuild-conv2d-backward-fft-f32.sh 755
for im2col_file in im2col_f32.cu im2col_f32.ptx im2col_f32.sm_86.cubin im2col_f32_abi.h; do
    copy_source "cuda/kernels/cudnn/$im2col_file" "cuda/kernels/cudnn/$im2col_file"
done
for im2col_script in build_im2col_f32_ptx.sh build_im2col_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$im2col_script" "cuda/kernels/cudnn/$im2col_script" 755
done
for spatial_file in spatial_transformer_f32.cu spatial_transformer_f32.ptx spatial_transformer_f32.sm_86.cubin spatial_transformer_f32_abi.h; do
    copy_source "cuda/kernels/cudnn/$spatial_file" "cuda/kernels/cudnn/$spatial_file"
done
for file in rnn_lstm_f32.cu rnn_lstm_f32.ptx rnn_lstm_f32.sm_86.cubin rnn_lstm_f32_abi.h \
    rnn_lstm_training_f32_abi.h rnn_lstm_backward_f32.cu rnn_lstm_backward_f32.ptx \
    rnn_lstm_backward_f32.sm_86.cubin rnn_lstm_backward_f32_abi.h; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
for script in build_rnn_lstm_f32_ptx.sh build_rnn_lstm_f32_cubin.sh \
    build_rnn_lstm_backward_f32_ptx.sh build_rnn_lstm_backward_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$script" "cuda/kernels/cudnn/$script" 755
done
for spatial_script in build_spatial_transformer_f32_ptx.sh build_spatial_transformer_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$spatial_script" "cuda/kernels/cudnn/$spatial_script" 755
done
for gnn_file in gnn_agg_simple_f32.cu gnn_agg_simple_f32.ptx gnn_agg_simple_f32.sm_86.cubin gnn_agg_simple_abi.h \
    gnn_mha_gat_f32.cu gnn_mha_gat_f32.ptx gnn_mha_gat_f32.sm_86.cubin gnn_mha_gat_f32_abi.h \
    gnn_mha_gat_v2_f32.cu gnn_mha_gat_v2_f32.ptx gnn_mha_gat_v2_f32.sm_86.cubin \
    gnn_mha_gat_v2_f32_abi.h; do
    copy_source "cuda/kernels/cudnn/$gnn_file" "cuda/kernels/cudnn/$gnn_file"
done
for gnn_script in build_gnn_agg_simple_f32_ptx.sh build_gnn_agg_simple_f32_cubin.sh \
    build_gnn_mha_gat_f32_ptx.sh build_gnn_mha_gat_f32_cubin.sh \
    build_gnn_mha_gat_v2_f32_ptx.sh build_gnn_mha_gat_v2_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$gnn_script" "cuda/kernels/cudnn/$gnn_script" 755
done
for file in gnn_mha_gat_v2_backward_f32.cu gnn_mha_gat_v2_backward_f32_abi.h \
    gnn_mha_gat_v2_backward_f32.ptx gnn_mha_gat_v2_backward_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
for file in build_gnn_mha_gat_v2_backward_f32_ptx.sh build_gnn_mha_gat_v2_backward_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file" 755
done
for file in gnn_mha_gat_backward_f32.cu gnn_mha_gat_backward_f32_abi.h \
    gnn_mha_gat_backward_f32.ptx gnn_mha_gat_backward_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
for file in build_gnn_mha_gat_backward_f32_ptx.sh build_gnn_mha_gat_backward_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file" 755
done
for file in multihead_attn_f32.cu multihead_attn_f32_abi.h multihead_attn_f32.ptx multihead_attn_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
for file in build_multihead_attn_f32_ptx.sh build_multihead_attn_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file" 755
done
copy_source cuda/kernels/cudnn/fft_causal_conv1d_f32.cu cuda/kernels/cudnn/fft_causal_conv1d_f32.cu
copy_source cuda/kernels/cudnn/fft_causal_conv1d_f32_abi.h cuda/kernels/cudnn/fft_causal_conv1d_f32_abi.h
copy_source cuda/kernels/cudnn/fft_causal_conv1d_f32.ptx cuda/kernels/cudnn/fft_causal_conv1d_f32.ptx
copy_source cuda/kernels/cudnn/fft_causal_conv1d_f32.sm_86.cubin cuda/kernels/cudnn/fft_causal_conv1d_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/build_fft_causal_conv1d_f32_ptx.sh cuda/kernels/cudnn/build_fft_causal_conv1d_f32_ptx.sh 755
copy_source cuda/kernels/cudnn/build_fft_causal_conv1d_f32_cubin.sh cuda/kernels/cudnn/build_fft_causal_conv1d_f32_cubin.sh 755
copy_source cuda/kernels/cudnn/verify_fft_causal_conv1d_f32_cubin.py cuda/kernels/cudnn/verify_fft_causal_conv1d_f32_cubin.py 755
copy_source cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.cu cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.cu
copy_source cuda/kernels/cudnn/fft_causal_conv1d_backward_f32_abi.h cuda/kernels/cudnn/fft_causal_conv1d_backward_f32_abi.h
copy_source cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.ptx cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.ptx
copy_source cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.sm_86.cubin cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/longfft_causal_conv1d_f32.cu cuda/kernels/cudnn/longfft_causal_conv1d_f32.cu
copy_source cuda/kernels/cudnn/longfft_causal_conv1d_f32_abi.h cuda/kernels/cudnn/longfft_causal_conv1d_f32_abi.h
copy_source cuda/kernels/cudnn/longfft_causal_conv1d_f32.ptx cuda/kernels/cudnn/longfft_causal_conv1d_f32.ptx
copy_source cuda/kernels/cudnn/longfft_causal_conv1d_f32.sm_86.cubin cuda/kernels/cudnn/longfft_causal_conv1d_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/build_longfft_causal_conv1d_f32_ptx.sh cuda/kernels/cudnn/build_longfft_causal_conv1d_f32_ptx.sh 755
copy_source cuda/kernels/cudnn/build_longfft_causal_conv1d_f32_cubin.sh cuda/kernels/cudnn/build_longfft_causal_conv1d_f32_cubin.sh 755
copy_source cuda/kernels/cudnn/verify_longfft_causal_conv1d_f32_cubin.py cuda/kernels/cudnn/verify_longfft_causal_conv1d_f32_cubin.py 755
copy_source cuda/kernels/cudnn/bn_finalize_f32.cu cuda/kernels/cudnn/bn_finalize_f32.cu
copy_source cuda/kernels/cudnn/bn_finalize_f32_abi.h cuda/kernels/cudnn/bn_finalize_f32_abi.h
copy_source cuda/kernels/cudnn/bn_finalize_f32.ptx cuda/kernels/cudnn/bn_finalize_f32.ptx
copy_source cuda/kernels/cudnn/bn_finalize_f32.sm_86.cubin cuda/kernels/cudnn/bn_finalize_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/build_fft_causal_conv1d_backward_f32_ptx.sh cuda/kernels/cudnn/build_fft_causal_conv1d_backward_f32_ptx.sh 755
copy_source cuda/kernels/cudnn/build_fft_causal_conv1d_backward_f32_cubin.sh cuda/kernels/cudnn/build_fft_causal_conv1d_backward_f32_cubin.sh 755
copy_source cuda/kernels/cudnn/build_bn_finalize_f32_ptx.sh cuda/kernels/cudnn/build_bn_finalize_f32_ptx.sh 755
copy_source cuda/kernels/cudnn/build_bn_finalize_f32_cubin.sh cuda/kernels/cudnn/build_bn_finalize_f32_cubin.sh 755
copy_source cuda/kernels/cudnn/verify_fft_causal_conv1d_backward_f32_cubin.py cuda/kernels/cudnn/verify_fft_causal_conv1d_backward_f32_cubin.py 755
copy_source cuda/kernels/cudnn/verify_bn_finalize_f32.sh cuda/kernels/cudnn/verify_bn_finalize_f32.sh 755
for file in divnorm_f32.cu divnorm_f32_abi.h divnorm_f32.ptx divnorm_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
for file in build_divnorm_f32_ptx.sh build_divnorm_f32_cubin.sh verify_divnorm_f32.sh; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file" 755
done
divnorm_fixture="$REPO_ROOT/cuda/kernels/cudnn/divnorm_f32"
sh "$REPO_ROOT/cuda/kernels/cudnn/verify_divnorm_f32.sh" "$divnorm_fixture.ptx" "$divnorm_fixture.sm_86.cubin"
for file in b2b_causal_conv1d_f32.cu b2b_causal_conv1d_f32_abi.h \
    b2b_causal_conv1d_f32.ptx b2b_causal_conv1d_f32.sm_86.cubin \
    rnn_tanh_f32.cu rnn_tanh_f32_abi.h rnn_tanh_f32.ptx rnn_tanh_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
for file in build_b2b_causal_conv1d_f32_ptx.sh build_b2b_causal_conv1d_f32_cubin.sh \
    verify_b2b_causal_conv1d_f32_cubin.py build_rnn_tanh_f32_ptx.sh build_rnn_tanh_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file" 755
done
copy_source cuda/kernels/cudnn/rnn_tanh_training_f32_abi.h cuda/kernels/cudnn/rnn_tanh_training_f32_abi.h
copy_source cuda/kernels/cudnn/rnn_dynamic_tanh_f32_abi.h cuda/kernels/cudnn/rnn_dynamic_tanh_f32_abi.h
copy_source cuda/kernels/cudnn/verify_rnn_tanh_f32_cubin.py cuda/kernels/cudnn/verify_rnn_tanh_f32_cubin.py 755
for ctc_file in ctc_f32.cu ctc_f32.ptx ctc_f32.sm_86.cubin ctc_f32_abi.h; do
    copy_source "cuda/kernels/cudnn/$ctc_file" "cuda/kernels/cudnn/$ctc_file"
done
for ctc_script in build_ctc_f32_ptx.sh build_ctc_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$ctc_script" "cuda/kernels/cudnn/$ctc_script" 755
done
for file in causal_conv1d_f32.cu causal_conv1d_f32.ptx causal_conv1d_f32.sm_86.cubin causal_conv1d_f32_abi.h \
    causal_conv1d_nwh_f32.cu causal_conv1d_nwh_f32.ptx causal_conv1d_nwh_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
for script in build_causal_conv1d_f32_ptx.sh build_causal_conv1d_f32_cubin.sh \
    build_causal_conv1d_nwh_f32_ptx.sh build_causal_conv1d_nwh_f32_cubin.sh verify_causal_conv1d_nwh_no_stack.py; do
    copy_source "cuda/kernels/cudnn/$script" "cuda/kernels/cudnn/$script" 755
done
for conv_file in conv3d.cu conv3d.ptx conv3d.sm_86.cubin conv3d_abi.h \
                 conv_bias.cu conv_bias.ptx conv_bias.sm_86.cubin conv_bias_abi.h; do
    copy_source "cuda/kernels/cudnn/$conv_file" "cuda/kernels/cudnn/$conv_file"
done
for softmax_file in softmax_f32.cu softmax_f32.ptx softmax_f32.sm_86.cubin softmax_f32_abi.h; do
    copy_source "cuda/kernels/cudnn/$softmax_file" "cuda/kernels/cudnn/$softmax_file"
done
for softmax_script in build_softmax_ptx.sh build_softmax_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$softmax_script" "cuda/kernels/cudnn/$softmax_script" 755
done
for activation_file in activation_f32.cu activation_f32.ptx activation_f32.sm_86.cubin activation_f32_abi.h; do
    copy_source "cuda/kernels/cudnn/$activation_file" "cuda/kernels/cudnn/$activation_file"
done
for activation_script in build_activation_ptx.sh build_activation_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$activation_script" "cuda/kernels/cudnn/$activation_script" 755
done
for norm_file in norm_forward.cu norm_forward.ptx norm_forward.sm_86.cubin norm_forward_abi.h; do
    copy_source "cuda/kernels/cudnn/$norm_file" "cuda/kernels/cudnn/$norm_file"
done
copy_source cuda/kernels/cudnn/rebuild-norm-forward.sh \
    cuda/kernels/cudnn/rebuild-norm-forward.sh 755
for norm_backward_file in norm_backward.cu norm_backward.ptx norm_backward.sm_86.cubin norm_backward_abi.h; do
    copy_source "cuda/kernels/cudnn/$norm_backward_file" "cuda/kernels/cudnn/$norm_backward_file"
done
copy_source cuda/kernels/cudnn/rebuild-norm-backward.sh \
    cuda/kernels/cudnn/rebuild-norm-backward.sh 755
copy_source cuda/kernels/philox4x32.h cuda/kernels/philox4x32.h
for file in op_tensor_f32.cu op_tensor_f32.ptx op_tensor_f32.sm_86.cubin op_tensor_f32_abi.h \
    tensor_fill_f32_abi.h tensor_update_f32_abi.h; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
for script in build_op_tensor_ptx.sh build_op_tensor_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$script" "cuda/kernels/cudnn/$script" 755
done
for sdpa_file in sdpa_forward.cu sdpa_forward.ptx sdpa_forward.sm_86.cubin sdpa_forward_abi.h; do
    copy_source "cuda/kernels/cudnn/$sdpa_file" "cuda/kernels/cudnn/$sdpa_file"
done
copy_source cuda/kernels/cudnn/rebuild-sdpa-forward.sh \
    cuda/kernels/cudnn/rebuild-sdpa-forward.sh 755
for sdpa_file in sdpa_device.h sdpa_backward.cu sdpa_backward.ptx sdpa_backward.sm_86.cubin sdpa_backward_abi.h; do
    copy_source "cuda/kernels/cudnn/$sdpa_file" "cuda/kernels/cudnn/$sdpa_file"
done
copy_source cuda/kernels/cudnn/rebuild-sdpa-backward.sh \
    cuda/kernels/cudnn/rebuild-sdpa-backward.sh 755
for pointwise_file in pointwise_f32.cu pointwise_f32.ptx pointwise_f32.sm_86.cubin pointwise_abi.h; do
    copy_source "cuda/kernels/cudnn/$pointwise_file" "cuda/kernels/cudnn/$pointwise_file"
done
for pointwise_script in build_pointwise_ptx.sh build_pointwise_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$pointwise_script" "cuda/kernels/cudnn/$pointwise_script" 755
done
for transform_file in transform_tensor_f32.cu transform_tensor_f32.ptx transform_tensor_f32.sm_86.cubin transform_tensor_abi.h; do
    copy_source "cuda/kernels/cudnn/$transform_file" "cuda/kernels/cudnn/$transform_file"
done
for transform_script in build_transform_tensor_ptx.sh build_transform_tensor_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$transform_script" "cuda/kernels/cudnn/$transform_script" 755
done
for kernel in lrn_f32 reduce_f32 dropout_f32; do
    for suffix in .cu .ptx .sm_86.cubin _abi.h; do
        copy_source "cuda/kernels/cudnn/$kernel$suffix" "cuda/kernels/cudnn/$kernel$suffix"
    done
done
for script in build_lrn_ptx.sh build_lrn_cubin.sh rebuild-reduce-f32.sh build_dropout_ptx.sh build_dropout_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$script" "cuda/kernels/cudnn/$script" 755
done
copy_source cuda/cudnn_pooling.c cuda/cudnn_pooling.c
copy_source cuda/cudnn_pooling_internal.h cuda/cudnn_pooling_internal.h
for pooling_file in pooling_f32_abi.h pooling_f32.cu pooling_f32.ptx pooling_f32.sm_86.cubin \
    resample_f32.ptx resample_f32.sm_86.cubin resample3d_f32.ptx resample3d_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$pooling_file" "cuda/kernels/cudnn/$pooling_file"
done
copy_source cuda/kernels/cudnn/rebuild-pooling-f32.sh \
    cuda/kernels/cudnn/rebuild-pooling-f32.sh 755
copy_source cuda/tests/cudnn_pooling.c tests/cudnn_pooling.c
copy_source cuda/tests/cudnn_batchnorm.c tests/cudnn_batchnorm.c
copy_source cuda/tests/cudnn_batchnorm_ex.c tests/cudnn_batchnorm_ex.c
copy_source cuda/tests/cudnn_batchnorm_training_mixed_gpu.c tests/cudnn_batchnorm_training_mixed_gpu.c
copy_source cuda/tests/cudnn_batchnorm_inference_mixed_gpu.c tests/cudnn_batchnorm_inference_mixed_gpu.c
copy_source cuda/tests/cudnn_batchnorm_inference_mixed_oracle.h tests/cudnn_batchnorm_inference_mixed_oracle.h
copy_source cuda/tests/cudnn_batchnorm_inference_mixed_oracle_test.c tests/cudnn_batchnorm_inference_mixed_oracle_test.c
copy_source cuda/tests/cudnn_batchnorm_inference_official_abi.c tests/cudnn_batchnorm_inference_official_abi.c
copy_source cuda/tests/run_cudnn_batchnorm_inference_static_fixtures.sh tests/run_cudnn_batchnorm_inference_static_fixtures.sh
for file in batchnorm_inference_f32_abi.h batchnorm_inference_f32.cu batchnorm_inference_f32.ptx batchnorm_inference_f32.sm_86.cubin \
    batchnorm_training_f32_abi.h batchnorm_training_f32.cu batchnorm_training_f32.ptx batchnorm_training_f32.sm_86.cubin \
    batchnorm_graph_f32_abi.h batchnorm_graph_f32.cu batchnorm_graph_f32.ptx batchnorm_graph_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
copy_source cuda/kernels/cudnn/rebuild-batchnorm-inference.sh cuda/kernels/cudnn/rebuild-batchnorm-inference.sh 755
copy_source cuda/curand_api.c cuda/curand_api.c
copy_source cuda/tests/curand_philox.c tests/curand_philox.c
for file in curand_philox.cu curand_philox.ptx curand_philox.sm_86.cubin curand_philox_abi.h; do
    copy_source "cuda/kernels/curand/$file" "cuda/kernels/curand/$file"
done
copy_source cuda/kernels/curand/rebuild.sh cuda/kernels/curand/rebuild.sh 755
for fft_file in fft32_abi.h fft64_abi.h fft_embedded_abi.h fft_kernels.cu fft_kernels.ptx fft_kernels.sm_86.cubin README.md; do
    copy_source "cuda/kernels/cufft/$fft_file" "cuda/kernels/cufft/$fft_file"
done
for fft_script in build_cubin.sh build_ptx.sh; do
    copy_source "cuda/kernels/cufft/$fft_script" "cuda/kernels/cufft/$fft_script" 755
done
for file in spmv.cu spmv_abi.h spmv.ptx spmv.sm_86.cubin \
    spmm.cu spmm_abi.h spmm.ptx spmm.sm_86.cubin sparse_device.cuh README.md; do
    copy_source "cuda/kernels/cusparse/$file" "cuda/kernels/cusparse/$file"
done
copy_source cuda/kernels/cusparse/rebuild-spmv.sh cuda/kernels/cusparse/rebuild-spmv.sh 755
for file in coo_abi.h spmv_coo.cu spmv_coo.ptx spmv_coo.sm_86.cubin \
    spmm_coo.cu spmm_coo.ptx spmm_coo.sm_86.cubin; do
    copy_source "cuda/kernels/cusparse/$file" "cuda/kernels/cusparse/$file"
done
copy_source cuda/kernels/cusparse/rebuild-coo.sh cuda/kernels/cusparse/rebuild-coo.sh 755
for file in spsv_abi.h spsv.cu spsv.ptx spsv.sm_86.cubin; do
    copy_source "cuda/kernels/cusparse/$file" "cuda/kernels/cusparse/$file"
done
copy_source cuda/kernels/cusparse/rebuild-spsv.sh cuda/kernels/cusparse/rebuild-spsv.sh 755
for file in legacy_abi.h legacy.cu legacy.ptx legacy.sm_86.cubin; do
    copy_source "cuda/kernels/cusparse/$file" "cuda/kernels/cusparse/$file"
done
copy_source cuda/kernels/cusparse/rebuild-legacy.sh cuda/kernels/cusparse/rebuild-legacy.sh 755
for file in legacy_sort_abi.h legacy_sort.cu legacy_sort.ptx legacy_sort.sm_86.cubin; do
    copy_source "cuda/kernels/cusparse/$file" "cuda/kernels/cusparse/$file"
done
copy_source cuda/kernels/cusparse/rebuild-legacy-sort.sh cuda/kernels/cusparse/rebuild-legacy-sort.sh 755
for file in sddmm_abi.h sddmm.cu sddmm.ptx sddmm.sm_86.cubin; do
    copy_source "cuda/kernels/cusparse/$file" "cuda/kernels/cusparse/$file"
done
copy_source cuda/kernels/cusparse/rebuild-sddmm.sh cuda/kernels/cusparse/rebuild-sddmm.sh 755
for file in spgemm_abi.h spgemm.cu spgemm.ptx spgemm.sm_86.cubin; do
    copy_source "cuda/kernels/cusparse/$file" "cuda/kernels/cusparse/$file"
done
copy_source cuda/kernels/cusparse/rebuild-spgemm.sh cuda/kernels/cusparse/rebuild-spgemm.sh 755
for component in cholesky_abi.h cholesky.cu cholesky.ptx cholesky.sm_86.cubin README.md; do
    copy_source "cuda/kernels/cusolver/$component" "cuda/kernels/cusolver/$component"
done
copy_source cuda/kernels/cusolver/rebuild-cholesky.sh \
    cuda/kernels/cusolver/rebuild-cholesky.sh 755
for file in complex_cholesky.cu complex_cholesky.ptx complex_cholesky.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$file" "cuda/kernels/cusolver/$file"
done
copy_source cuda/kernels/cusolver/rebuild-complex-cholesky.sh \
    cuda/kernels/cusolver/rebuild-complex-cholesky.sh 755
for file in potri_abi.h potri.cu potri.ptx potri.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$file" "cuda/kernels/cusolver/$file"
done
copy_source cuda/kernels/cusolver/rebuild-potri.sh cuda/kernels/cusolver/rebuild-potri.sh 755
for component in lu_abi.h lu.cu lu.ptx lu.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$component" "cuda/kernels/cusolver/$component"
done
copy_source cuda/kernels/cusolver/rebuild-lu.sh cuda/kernels/cusolver/rebuild-lu.sh 755
for component in geqrf_abi.h geqrf.cu geqrf.ptx geqrf.sm_86.cubin \
    orgqr_abi.h orgqr.cu orgqr.ptx orgqr.sm_86.cubin \
    ormqr_abi.h ormqr.cu ormqr.ptx ormqr.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$component" "cuda/kernels/cusolver/$component"
done
copy_source cuda/kernels/cusolver/rebuild-geqrf.sh \
    cuda/kernels/cusolver/rebuild-geqrf.sh 755
for file in gesvd_abi.h gesvd.cu gesvd.ptx gesvd.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$file" "cuda/kernels/cusolver/$file"
done
copy_source cuda/kernels/cusolver/rebuild-gesvd.sh \
    cuda/kernels/cusolver/rebuild-gesvd.sh 755
for file in complex_ungqr.cu complex_ungqr.ptx complex_ungqr.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$file" "cuda/kernels/cusolver/$file"
done
copy_source cuda/kernels/cusolver/rebuild-complex-ungqr.sh \
    cuda/kernels/cusolver/rebuild-complex-ungqr.sh 755
for file in complex_unmqr_abi.h complex_unmqr.cu complex_unmqr.ptx \
    complex_unmqr.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$file" "cuda/kernels/cusolver/$file"
done
copy_source cuda/kernels/cusolver/rebuild-complex-unmqr.sh \
    cuda/kernels/cusolver/rebuild-complex-unmqr.sh 755
for component in eigen_abi.h eigen.cu eigen.ptx eigen.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$component" "cuda/kernels/cusolver/$component"
done
copy_source cuda/kernels/cusolver/rebuild-eigen.sh \
    cuda/kernels/cusolver/rebuild-eigen.sh 755
for component in complex_gesvd_abi.h complex_gesvd.cu complex_gesvd.ptx \
    complex_gesvd.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$component" "cuda/kernels/cusolver/$component"
done
copy_source cuda/kernels/cusolver/rebuild-complex-gesvd.sh \
    cuda/kernels/cusolver/rebuild-complex-gesvd.sh 755
for component in gesvda_abi.h gesvda.cu gesvda.ptx gesvda.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$component" "cuda/kernels/cusolver/$component"
done
copy_source cuda/kernels/cusolver/rebuild-gesvda.sh \
    cuda/kernels/cusolver/rebuild-gesvda.sh 755
copy_source cuda/kernels/cusolver/sytrf_abi.h cuda/kernels/cusolver/sytrf_abi.h
copy_source cuda/kernels/cusolver/sytrf.cu cuda/kernels/cusolver/sytrf.cu
copy_source cuda/kernels/cusolver/sytrf.ptx cuda/kernels/cusolver/sytrf.ptx
copy_source cuda/kernels/cusolver/sytrf.sm_86.cubin cuda/kernels/cusolver/sytrf.sm_86.cubin
copy_source cuda/kernels/cusolver/sytrs_abi.h cuda/kernels/cusolver/sytrs_abi.h
copy_source cuda/kernels/cusolver/sytrs.cu cuda/kernels/cusolver/sytrs.cu
copy_source cuda/kernels/cusolver/sytrs.ptx cuda/kernels/cusolver/sytrs.ptx
copy_source cuda/kernels/cusolver/sytrs.sm_86.cubin cuda/kernels/cusolver/sytrs.sm_86.cubin
copy_source cuda/kernels/cusolver/sytrf_host.c cuda/kernels/cusolver/sytrf_host.c
copy_source cuda/kernels/cusolver/sytrf_host.h cuda/kernels/cusolver/sytrf_host.h
copy_source cuda/kernels/cusolver/rebuild-sytrf.sh cuda/kernels/cusolver/rebuild-sytrf.sh 755
copy_source cuda/kernels/cusolver/rebuild-sytrs.sh cuda/kernels/cusolver/rebuild-sytrs.sh 755
copy_source cuda/kernels/cusolver/gesvdj.cu cuda/kernels/cusolver/gesvdj.cu
copy_source cuda/kernels/cusolver/gesvdj_abi.h cuda/kernels/cusolver/gesvdj_abi.h
copy_source cuda/kernels/cusolver/gesvdj.ptx cuda/kernels/cusolver/gesvdj.ptx
copy_source cuda/kernels/cusolver/gesvdj.sm_86.cubin cuda/kernels/cusolver/gesvdj.sm_86.cubin
copy_source cuda/kernels/cusolver/rebuild-gesvdj.sh cuda/kernels/cusolver/rebuild-gesvdj.sh 755
for file in complex_geqrf.cu complex_geqrf.ptx complex_geqrf.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$file" "cuda/kernels/cusolver/$file"
done
copy_source cuda/kernels/cusolver/rebuild-complex-geqrf.sh \
    cuda/kernels/cusolver/rebuild-complex-geqrf.sh 755
copy_source cuda/kernels/cusolver/rebuild-orgqr.sh \
    cuda/kernels/cusolver/rebuild-orgqr.sh 755
copy_source cuda/kernels/cusolver/rebuild-ormqr.sh \
    cuda/kernels/cusolver/rebuild-ormqr.sh 755
copy_source dlss/elfhost.c dlss/elfhost.c
copy_source dlss/elfhost.h dlss/elfhost.h
copy_source dlss/lnxlibc.c dlss/lnxlibc.c
copy_source dlss/lnxlibc.h dlss/lnxlibc.h
copy_source dlss/zstd/LICENSE licenses/zstd/LICENSE
copy_source LICENSE LICENSE

verify_sha256() {
    local path=$1
    local expected=$2
    local actual
    [[ -f $path && ! -L $path ]] || fail "missing fixture: $path"
    actual=$(shasum -a 256 "$path" | awk '{print $1}')
    [[ $actual == "$expected" ]] || fail "fixture SHA-256 mismatch: $path ($actual)"
}

copy_renderer_member() {
    local member=$1
    local destination=$2
    local mode=$3
    local expected
    local actual
    expected=$(renderer_archive_member_sha256 "$member") ||
        fail "upstream checksum manifest has no unique SHA-256 for $member"
    mkdir -p "$(dirname "$package_root/$destination")"
    tar -xOf "$RENDERER_ARCHIVE" "$member" > "$package_root/$destination" ||
        fail "cannot extract upstream renderer member: $member"
    chmod "$mode" "$package_root/$destination"
    actual=$(shasum -a 256 "$package_root/$destination" | awk '{print $1}')
    [[ $actual == "$expected" ]] || fail "upstream renderer member hash mismatch: $member"
}

include_renderer() {
    local renderer_path="$package_root/renderer/libvulkan_nouveau.dylib"
    local install_name
    local signature_details
    local dependency
    mkdir -p "$package_root/renderer/licenses"
    copy_renderer_member "$RENDERER_MEMBER" renderer/libvulkan_nouveau.dylib 755
    copy_renderer_member pkgroot/licenses/Mesa-license.rst renderer/licenses/Mesa-license.rst 644
    copy_renderer_member pkgroot/licenses/NOTICE.txt renderer/licenses/NOTICE.txt 644
    copy_renderer_member pkgroot/licenses/NullMoth-LICENSE-PolyForm-Noncommercial-1.0.0.txt \
        renderer/licenses/NullMoth-LICENSE-PolyForm-Noncommercial-1.0.0.txt 644
    copy_source licenses/nvk-rust-crates.txt renderer/licenses/nvk-rust-crates.txt
    verify_sha256 "$package_root/renderer/licenses/nvk-rust-crates.txt" "$NAK_LICENSE_SHA256"

    [[ $(lipo -archs "$renderer_path") == x86_64 ]] ||
        fail 'upstream renderer is not the required thin x86_64 Mach-O dylib'
    codesign --verify --strict "$renderer_path" >/dev/null 2>&1 ||
        fail 'upstream renderer failed codesign --verify --strict'
    signature_details=$(codesign -dv --verbose=4 "$renderer_path" 2>&1) ||
        fail 'cannot inspect upstream renderer signature'
    grep -Fq 'Signature=adhoc' <<< "$signature_details" ||
        fail 'upstream renderer no longer has its verified ad-hoc signature'
    install_name=$(otool -D "$renderer_path" | sed -n '2s/^[[:space:]]*//p')
    [[ $install_name == '@rpath/libvulkan_nouveau.dylib' ]] ||
        fail "upstream renderer has an unexpected install name: ${install_name:-<none>}"
    while IFS= read -r dependency; do
        [[ $dependency == "$install_name" ]] && continue
        case "$dependency" in
            /usr/lib/*|/System/Library/*) ;;
            *) fail "upstream renderer has an unpinned external dependency: $dependency" ;;
        esac
    done < <(otool -L "$renderer_path" | sed -n '2,$s/^[[:space:]]*\(.*\) (compatibility version.*$/\1/p')

    cat > "$package_root/renderer/PROVENANCE.txt" <<'EOF'
NVK renderer provenance

This unmodified x86_64 renderer is from the official NullMoth NVIDIA driver
v3.1 package and source release. The upstream release commit is 900470d:
https://github.com/nullmoth/nvidia-macos-driver/releases/tag/v3.1
Source repository: https://github.com/nullmoth/nvidia-macos-driver
The NVK source/build chain is nvk/nvk-macos.patch,
nvk/nvk-upstream-nak.patch, and build/build_nvk.sh. The upstream v3.1 source
pins Mesa 90a959eb (26.3.0-rc3). Its package NOTICE pins Vulkan-Headers
1.4.367 (9fbc2a782ee3f8a4db64e7d991e23da75e893f44) and the Vulkan-Loader
1.4.367 source (aa6dee8385afe4b2cc0152d086af2184743e16fd). This SDK bundles
the NVK ICD only; it does not bundle that loader.

Official input package: nullmoth-nvidia-3.1.tar.gz
Package SHA-256: e59b3183c53c9946fd123613bb06536a4a5c587120cb5383e62db6f1f672e4a1
Archive member: pkgroot/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib
Renderer SHA-256: 90913f3c71aebe0648bdc6c69932bd4baf64a436edb528ac2c8f87fa568d0ff2
The packaged dylib is byte-for-byte unchanged. Its upstream ad-hoc code
signature is preserved and verified with codesign --verify --strict. Its
only non-self dependencies are Apple system libraries and frameworks.

License and attribution files are preserved under renderer/licenses. Mesa's
license and NullMoth's package notice/license came from the verified package.
The NAK Rust-crate license notice is from the matching v3.1 source tag.
EOF
}

include_self_built_renderer() {
    local renderer_path="$package_root/renderer/libvulkan_nouveau.dylib"
    local raw_renderer="$RENDERER_BUILD_DIR/libvulkan_nouveau.dylib"
    local mesa_base
    local line
    local expected
    local source_path
    local actual
    local source_revision_sha
    local source_dirty_inputs
    local license_revision_sha
    local test_log
    local signature_check_dir
    local signature_check_renderer
    local signature_details
    local install_name
    local dependency

    mkdir -p "$package_root/renderer/licenses" \
        "$package_root/renderer/source" \
        "$package_root/renderer/tests"

    git -C "$RENDERER_SOURCE_DIR" cat-file -e "$self_renderer_source_revision^{commit}" ||
        fail "renderer source revision is absent from this checkout: $self_renderer_source_revision"
    source_dirty_inputs=$(git -C "$RENDERER_SOURCE_DIR" status --porcelain=v1 --untracked-files=all \
        --ignore-submodules=all -- build/build_nvk.sh nvk/ LICENSE licenses/nvk-rust-crates.txt)
    [[ -z $source_dirty_inputs ]] || fail 'renderer provenance says clean, but NVK source inputs are dirty'
    actual=$(shasum -a 256 "$RENDERER_SOURCE_DIR/build/build_nvk.sh" | awk '{print $1}')
    [[ $actual == "$self_renderer_builder_sha256" ]] || fail 'build/build_nvk.sh SHA-256 does not match renderer provenance'
    source_revision_sha=$(git -C "$RENDERER_SOURCE_DIR" show "$self_renderer_source_revision:build/build_nvk.sh" | shasum -a 256 | awk '{print $1}')
    [[ $source_revision_sha == "$self_renderer_builder_sha256" ]] || fail 'renderer builder does not match the recorded source revision'
    actual=$(shasum -a 256 "$RENDERER_SOURCE_DIR/LICENSE" | awk '{print $1}')
    license_revision_sha=$(git -C "$RENDERER_SOURCE_DIR" show "$self_renderer_source_revision:LICENSE" | shasum -a 256 | awk '{print $1}')
    [[ $actual == "$license_revision_sha" ]] || fail 'NullMoth PolyForm license differs from the recorded source revision'

    IFS= read -r mesa_base < "$RENDERER_BUILD_DIR/source-inputs.txt" || fail 'empty renderer source-inputs.txt'
    [[ $mesa_base =~ ^[0-9a-f]{40}$ ]] || fail 'source-inputs.txt must begin with the full Mesa base commit'
    [[ $(cat "$RENDERER_SOURCE_DIR/nvk/MESA_BASE") == "$mesa_base" ]] || fail 'Mesa base differs from the source-inputs manifest'
    [[ $(git -C "$RENDERER_SOURCE_DIR" show "$self_renderer_source_revision:nvk/MESA_BASE") == "$mesa_base" ]] ||
        fail 'Mesa base does not match the recorded source revision'
    copy_source build/build_nvk.sh renderer/source/build/build_nvk.sh 755 "$RENDERER_SOURCE_DIR"
    copy_source nvk/MESA_BASE renderer/source/nvk/MESA_BASE 644 "$RENDERER_SOURCE_DIR"
    actual=$(shasum -a 256 "$RENDERER_SOURCE_DIR/nvk/WARNINGS" | awk '{print $1}')
    source_revision_sha=$(git -C "$RENDERER_SOURCE_DIR" show "$self_renderer_source_revision:nvk/WARNINGS" | shasum -a 256 | awk '{print $1}')
    [[ $actual == "$source_revision_sha" ]] || fail 'NVK warning ceiling differs from the recorded source revision'
    copy_source nvk/WARNINGS renderer/source/nvk/WARNINGS 644 "$RENDERER_SOURCE_DIR"

    local first=1
    while IFS= read -r line || [[ -n $line ]]; do
        if ((first)); then
            first=0
            continue
        fi
        [[ $line =~ ^([0-9a-f]{64})[[:space:]]+([^[:space:]]+)$ ]] ||
            fail "invalid source-inputs entry: $line"
        expected=${BASH_REMATCH[1]}
        source_path=${BASH_REMATCH[2]}
        [[ $source_path == nvk/* && $source_path != *../* && $source_path != */.. ]] ||
            fail "source-inputs path is outside nvk/: $source_path"
        [[ -f $RENDERER_SOURCE_DIR/$source_path && ! -L $RENDERER_SOURCE_DIR/$source_path ]] ||
            fail "renderer source input is missing or not regular: $source_path"
        actual=$(shasum -a 256 "$RENDERER_SOURCE_DIR/$source_path" | awk '{print $1}')
        [[ $actual == "$expected" ]] || fail "source input SHA-256 differs from source-inputs.txt: $source_path"
        source_revision_sha=$(git -C "$RENDERER_SOURCE_DIR" show "$self_renderer_source_revision:$source_path" | shasum -a 256 | awk '{print $1}')
        [[ $source_revision_sha == "$expected" ]] || fail "source input differs from the recorded git revision: $source_path"
        copy_source "$source_path" "renderer/source/$source_path" 644 "$RENDERER_SOURCE_DIR"
    done < "$RENDERER_BUILD_DIR/source-inputs.txt"
    ((first == 0)) || fail 'source-inputs.txt has no Mesa base commit'

    actual=$(shasum -a 256 "$RENDERER_BUILD_DIR/nvk-rust-crates.txt" | awk '{print $1}')
    source_revision_sha=$(git -C "$RENDERER_SOURCE_DIR" show "$self_renderer_source_revision:licenses/nvk-rust-crates.txt" | shasum -a 256 | awk '{print $1}')
    [[ $actual == "$source_revision_sha" ]] || fail 'build NAK Rust-crate license list differs from the recorded source revision'
    cmp -s "$RENDERER_BUILD_DIR/nvk-rust-crates.txt" "$RENDERER_SOURCE_DIR/licenses/nvk-rust-crates.txt" ||
        fail 'build NAK Rust-crate license list differs from the checked-in license list'

    actual=$(shasum -a 256 "$raw_renderer" | awk '{print $1}')
    [[ $actual == "$self_renderer_raw_sha256" ]] || fail 'raw renderer changed after provenance validation'
    actual=$(shasum -a 256 "$self_renderer_candidate" | awk '{print $1}')
    [[ $actual == "$self_renderer_sha256" ]] || fail 'renderer candidate changed after provenance validation'
    [[ $(lipo -archs "$raw_renderer") == x86_64 && $(lipo -archs "$self_renderer_candidate") == x86_64 ]] ||
        fail 'self-built renderer must be a thin x86_64 Mach-O dylib'
    codesign --verify --strict "$self_renderer_candidate" >/dev/null 2>&1 ||
        fail 'self-built renderer candidate failed codesign --verify --strict'
    signature_details=$(codesign -dv --verbose=4 "$self_renderer_candidate" 2>&1) ||
        fail 'cannot inspect self-built renderer signature'
    grep -Fq 'Signature=adhoc' <<< "$signature_details" || fail 'self-built renderer must retain its ad-hoc signature'
    grep -Fq 'Identifier=org.geekaudio.nvk-cuda.renderer' <<< "$signature_details" ||
        fail 'self-built renderer has an unexpected ad-hoc signature identifier'
    signature_check_dir=$(mktemp -d "$stage/renderer-signature-check.XXXXXX")
    signature_check_renderer="$signature_check_dir/libvulkan_nouveau.dylib"
    install -m 755 "$raw_renderer" "$signature_check_renderer"
    codesign --force --sign - --identifier org.geekaudio.nvk-cuda.renderer \
        "$signature_check_renderer" >/dev/null || fail 'cannot reproduce the self-built renderer ad-hoc signature'
    actual=$(shasum -a 256 "$signature_check_renderer" | awk '{print $1}')
    [[ $actual == "$self_renderer_sha256" ]] || fail 'signed renderer is not the reproducible ad-hoc signature of the recorded raw build'
    rm -rf "$signature_check_dir"

    install_name=$(otool -D "$self_renderer_candidate" | sed -n '2s/^[[:space:]]*//p')
    [[ $install_name == '@rpath/libvulkan_nouveau.dylib' ]] ||
        fail "self-built renderer has an unexpected install name: ${install_name:-<none>}"
    while IFS= read -r dependency; do
        [[ $dependency == "$install_name" ]] && continue
        case "$dependency" in
            /usr/lib/*|/System/Library/*) ;;
            *) fail "self-built renderer has an unpinned external dependency: $dependency" ;;
        esac
    done < <(otool -L "$self_renderer_candidate" | sed -n '2,$s/^[[:space:]]*\(.*\) (compatibility version.*$/\1/p')

    install -m 755 "$self_renderer_candidate" "$renderer_path"
    verify_sha256 "$renderer_path" "$self_renderer_sha256"
    install -m 644 "$RENDERER_BUILD_DIR/source-inputs.txt" "$package_root/renderer/source-inputs.txt"
    install -m 644 "$RENDERER_BUILD_DIR/exports.txt" "$package_root/renderer/exports.txt"
    install -m 644 "$RENDERER_BUILD_DIR/BUILD.txt" "$package_root/renderer/BUILD.txt"
    install -m 644 "$RENDERER_BUILD_DIR/nvk-rust-crates.txt" "$package_root/renderer/licenses/nvk-rust-crates.txt"
    install -m 644 "$RENDERER_BUILD_DIR/mesa/docs/license.rst" "$package_root/renderer/licenses/Mesa-license.rst"
    copy_source LICENSE renderer/licenses/NullMoth-LICENSE-PolyForm-Noncommercial-1.0.0.txt 644 "$RENDERER_SOURCE_DIR"
    install -m 755 "$self_renderer_virtual52_cubin" "$package_root/renderer/tests/virtual52-sm86.cubin"
    install -m 644 "$self_renderer_test_report" "$package_root/renderer/tests/GPU-TESTS.txt"
    verify_sha256 "$package_root/renderer/tests/virtual52-sm86.cubin" "$self_renderer_virtual52_sha256"
    test_log="$package_root/renderer/tests/GPU-TESTS.txt"
    grep -Fqx "source_revision=$self_renderer_source_revision" "$test_log" || fail 'raw GPU report has the wrong renderer source revision'
    grep -Fqx "renderer_raw_sha256=$self_renderer_raw_sha256" "$test_log" || fail 'raw GPU report has the wrong raw renderer hash'
    grep -Fqx "renderer_sha256=$self_renderer_sha256" "$test_log" || fail 'raw GPU report has the wrong signed renderer hash'
    grep -Fqx "virtual52_sha256=$self_renderer_virtual52_sha256" "$test_log" || fail 'raw GPU report has the wrong virtual sm_52 fixture hash'
    grep -Eq '^\$ vector_add (.*\/)?(vendor-vector-raw-sm52\.ptxlinked\.cubin|virtual52-sm86\.cubin)$' "$test_log" ||
        fail 'raw GPU report does not show direct execution of the unmodified virtual sm_52 cubin'
    for count in 1 64 65 4099; do
        grep -Fq "PASS vector_add n=$count block=64 (results and guard words)" "$test_log" ||
            fail "raw GPU report is missing the raw virtual sm_52 vector gate for n=$count"
    done
    grep -Fq '$ nvvm_vector --expect-target sm_52' "$test_log" || fail 'raw GPU report is missing the vendor NVVM sm_52 target gate'
    grep -Fq 'PASS vector_add n=259 block=64 target=sm_52; 259 values and 2 guards verified' "$test_log" ||
        fail 'raw GPU report is missing the vendor NVVM sm_52 numerical gate'
    grep -Fq '$ driver_link --require-external-call' "$test_log" || fail 'raw GPU report is missing the required external-call command'
    grep -Fq "PASS cross-module driver_link_external ($self_renderer_external_call_pass CPU-reference values and guards)" "$test_log" ||
        fail 'raw GPU report external-call results do not match renderer provenance'
    grep -Fq 'PASS external device-function call executed from the linked module' "$test_log" ||
        fail 'raw GPU report does not confirm external device-call execution'
    grep -Fq '$ numba-cuda-python tests/numba_jit.py --libdevice --nextafter' "$test_log" ||
        fail 'raw GPU report is missing the Numba libdevice and nextafter command'
    grep -Fq "PASS upstream @cuda.jit CUDA libdevice sin count=$self_renderer_numba_sin_count guards=2 max_error=$self_renderer_numba_sin_error stream=event-verified" "$test_log" ||
        fail 'raw GPU report Numba sin results do not match renderer provenance'
    grep -Fq "PASS upstream @cuda.jit CUDA libdevice nextafter count=$self_renderer_numba_nextafter_count guards=2 bitwise=exact stream=event-verified" "$test_log" ||
        fail 'raw GPU report Numba nextafter results do not match renderer provenance'

    printf 'renderer/libvulkan_nouveau.dylib\n' > "$package_root/renderer/DEPENDENCIES.txt"
    otool -L "$renderer_path" | sed -n '2,$p' >> "$package_root/renderer/DEPENDENCIES.txt"
    self_renderer_source_inputs_sha256=$(shasum -a 256 "$package_root/renderer/source-inputs.txt" | awk '{print $1}')
    self_renderer_exports_sha256=$(shasum -a 256 "$package_root/renderer/exports.txt" | awk '{print $1}')
    self_renderer_build_record_sha256=$(shasum -a 256 "$package_root/renderer/BUILD.txt" | awk '{print $1}')
    self_renderer_nak_license_sha256=$(shasum -a 256 "$package_root/renderer/licenses/nvk-rust-crates.txt" | awk '{print $1}')
    self_renderer_mesa_license_sha256=$(shasum -a 256 "$package_root/renderer/licenses/Mesa-license.rst" | awk '{print $1}')
    self_renderer_nullmoth_license_sha256=$(shasum -a 256 "$package_root/renderer/licenses/NullMoth-LICENSE-PolyForm-Noncommercial-1.0.0.txt" | awk '{print $1}')
    cat > "$package_root/renderer/PROVENANCE.txt" <<EOF
NVK renderer provenance

Renderer class: locally built NVK from a GeekAudio/HighDelay-derived source
checkout; this is not an official prebuilt NullMoth v3.1 renderer.
Source project: $self_renderer_source_project
Source git revision: $self_renderer_source_revision (clean source inputs)
Build script SHA-256: $self_renderer_builder_sha256
Input provenance SHA-256: $self_renderer_provenance_sha256
Source-input manifest SHA-256: $self_renderer_source_inputs_sha256
Build record SHA-256: $self_renderer_build_record_sha256
Export list SHA-256: $self_renderer_exports_sha256
Mesa base commit: $mesa_base
Raw build renderer SHA-256: $self_renderer_raw_sha256
Signed renderer SHA-256: $self_renderer_sha256
The signed renderer is byte-for-byte the deterministic ad-hoc signature of
the raw build with identifier org.geekaudio.nvk-cuda.renderer. The raw build
and packaged signed candidate were verified separately. The packaged renderer
is not modified after the hardware tests.

Runtime dependencies are listed in DEPENDENCIES.txt. Source-input files whose
hashes appear in source-inputs.txt are preserved under source/. The builder,
Mesa base marker, warning ceiling, Mesa license, NullMoth PolyForm license,
and the exact NAK Rust-crate license list are retained with their SHA-256
values: Mesa=$self_renderer_mesa_license_sha256,
NullMoth=$self_renderer_nullmoth_license_sha256, NAK=$self_renderer_nak_license_sha256.

Hardware gates: RTX 3080 / sm_86 on Intel x86_64 macOS.
The unmodified virtual sm_52 nvJitLink cubin SHA-256 is
$self_renderer_virtual52_sha256. It was passed directly to vector_add at four
sizes with guards. Separately, nvvm_vector compiled vendor NVVM IR, confirmed
the original sm_52 PTX target, and passed its 259-value numeric test with guards.
Cross-module external-call result: $self_renderer_external_call_values values.
Stock NVVM Numba libdevice sin: $self_renderer_numba_sin_count results,
maximum absolute error $self_renderer_numba_sin_error, guards passed.
Stock NVVM Numba nextafter: $self_renderer_numba_nextafter_count results,
bitwise exact.
Recorded test commands and results: tests/GPU-TESTS.txt (SHA-256 $self_renderer_test_report_sha256).
The report binds both renderer hashes, source revision, and the exact raw
virtual sm_52 fixture hash. Its input manifest path was
$self_renderer_virtual52_relative; the fixture is preserved as
tests/virtual52-sm86.cubin (physical sm_86, virtual sm_52). It records the
hardware commands and results.
EOF
}

verify_nvptx_fixture() {
    local path=$1
    local kernel=$2
    grep -Fqx '.target sm_86' "$path" || fail "fixture is not targeted at sm_86: $path"
    grep -Eq "^\.version ${3:-7}\.[0-9]+$" "$path" || fail "fixture has no supported PTX version: $path"
    grep -Fq ".visible .entry $kernel(" "$path" || fail "fixture is missing kernel entry $kernel: $path"
}

eigen_fixture="$REPO_ROOT/cuda/kernels/cusolver/eigen"
verify_sha256 "$eigen_fixture.ptx" 4eef2e3e86305e7cddc976619f0b8833750d077851e9eeae5062216a536a21e6
verify_sha256 "$eigen_fixture.sm_86.cubin" 20391e9c766c5d6ab555727cd6a31498dd52589549ae8d9543d5b9de3594ae07
for entry in nvk_cusolver_ssyevd nvk_cusolver_dsyevd \
             nvk_cusolver_cheevd nvk_cusolver_zheevd \
             nvk_cusolver_ssyevj nvk_cusolver_dsyevj \
             nvk_cusolver_cheevj nvk_cusolver_zheevj; do
    verify_nvptx_fixture "$eigen_fixture.ptx" "$entry" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 88 \
        --ptx "$eigen_fixture.ptx" --cubin "$eigen_fixture.sm_86.cubin" ||
        fail "cuSOLVER eigen PTX/cubin ABI verification failed: $entry"
done

verify_cusolver_image() {
    local fixture="$REPO_ROOT/cuda/kernels/cusolver/$1"
    local parameter_size=$2
    verify_sha256 "$fixture.ptx" "$3"
    verify_sha256 "$fixture.sm_86.cubin" "$4"
    shift 4
    local entry
    for entry in "$@"; do
        verify_nvptx_fixture "$fixture.ptx" "$entry" 8
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size "$parameter_size" \
            --ptx "$fixture.ptx" --cubin "$fixture.sm_86.cubin" ||
            fail "cuSOLVER PTX/cubin ABI verification failed: $entry"
    done
}

verify_cusolver_image gesvd 88 \
    7a1afd376b3cd3d6f7c7b87db088ac19b3d7ad05151b904552c9321f725dd86a \
    ebe326fab4cd8e6d432418fccc397bc96f438643e2dd4a59c9c83c05ee90b5af \
    nvk_cusolver_sgesvd nvk_cusolver_dgesvd
verify_cusolver_image complex_gesvd 88 \
    e48aed6759c0c0efe1c7320ed065c82fa6d275a73094d146d3dca35bb4a78453 \
    71ee17c1d4063a67b0f4e8ba84ccaa08f3ea8dc8dfaa3689571107062f60b968 \
    nvk_cusolver_cgesvd nvk_cusolver_zgesvd
verify_cusolver_image gesvda 136 \
    8c92c5e4a2164b4cbd2ba0a4e451734410a5eadfb7b451b2de49470e24e1c478 \
    80debe6f37361677821cc4fdad5394c114c2d186613c9a8cbde4e4eb6b480e08 \
    nvk_cusolver_sgesvda_f32 nvk_cusolver_sgesvda_f64 \
    nvk_cusolver_sgesvda_c32 nvk_cusolver_sgesvda_c64
verify_cusolver_image sytrf 40 \
    3f7174f66367701cba6f96abce3e822f82b60a572e647dcc1f369e849afd224e \
    09588bcb62a434ddc015c8ee4c9681fad5b5c2f26e57135f3fc9c2e6e52244c5 \
    nvk_cusolver_ssytrf nvk_cusolver_dsytrf nvk_cusolver_csytrf nvk_cusolver_zsytrf
verify_cusolver_image sytrs 56 \
    ceb0ecbbd0a9cba377cdcf45cc22f3f4705328b03611e58b00a19e1cd69790c2 \
    40edd51fbc881dc6dd4930417dd88430a621128f1407076da0f6975afddd7185 \
    nvk_cusolver_ssytrs nvk_cusolver_dsytrs nvk_cusolver_csytrs nvk_cusolver_zsytrs
verify_cusolver_image gesvdj 160 \
    b5193c2e6473463f283f05ca10f5e6e439cefddcb23ef477a959ad11e7d3abc2 \
    c7a8a4539ed380e48fdfe112f32847cdedc63cdab8f07829389e4e515a604d56 \
    nvk_cusolver_sgesvdj_compute nvk_cusolver_dgesvdj_compute nvk_cusolver_cgesvdj_compute nvk_cusolver_zgesvdj_compute \
    nvk_cusolver_sgesvdj_finish nvk_cusolver_dgesvdj_finish nvk_cusolver_cgesvdj_finish nvk_cusolver_zgesvdj_finish

verify_sha256 "$REPO_ROOT/cuda/kernels/vector_add.clang.ptx" \
    4c2b8926166d29acd648e3cc6ea9bff06a26d94edc2c400baec8db0fb80474e6
verify_sha256 "$REPO_ROOT/cuda/kernels/vector_add.sm_86.nvfatbin" \
    343cbe0dbc4ce0e84d7cad4952cc3cf20882d16915feb4410c56a1cd678b096a
verify_nvptx_fixture "$REPO_ROOT/cuda/kernels/vector_add.clang.ptx" vector_add
verify_sha256 "$REPO_ROOT/cuda/tests/llama-scale/LICENSE.llama.cpp" \
    94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d
verify_sha256 "$REPO_ROOT/cuda/tests/llama-scale/scale.sm_86.cubin" \
    357a202a6c39136e39a60dddbd587899a8c4e0f106af56ff5ec3d3b48e0b57ec

vectors_fixture="$REPO_ROOT/cuda/kernels/cublas/vectors"
verify_sha256 "$vectors_fixture.ptx" 5423e6cb131132b4f425a90b9c9cee3d02803f1de6ab5d0f108541bbbdfbde56
verify_sha256 "$vectors_fixture.sm_86.cubin" 5dadd362d4770d6a96393d7fc5e8817e2e4363a0931eef38893448539f4102de
for fixture in vector_f32_host:40 vector_f32_device:40 gemv_f32_host:56 gemv_f32_device:64; do
    kernel="nvk_cublas_${fixture%:*}"
    parameter_size=${fixture#*:}
    verify_nvptx_fixture "$vectors_fixture.ptx" "$kernel"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$kernel" --parameter-size "$parameter_size" \
        --ptx "$vectors_fixture.ptx" --cubin "$vectors_fixture.sm_86.cubin" ||
        fail "cuBLAS $kernel PTX/cubin ABI verification failed"
done
vectors_double_fixture="$REPO_ROOT/cuda/kernels/cublas/vectors_double"
verify_sha256 "$vectors_double_fixture.ptx" 6faf695c4654a5d23539b1c944a365291290d11d40b54cd981276fa32f50615a
verify_sha256 "$vectors_double_fixture.sm_86.cubin" edbbea430671f45e80862baab61fbd2ed889a9e82ac367dcd541d61325dbe81d
for fixture in vector_f64_host:40 vector_f64_device:40 gemv_f64_host:64 gemv_f64_device:64; do
    kernel="nvk_cublas_${fixture%:*}"
    verify_nvptx_fixture "$vectors_double_fixture.ptx" "$kernel"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$kernel" --parameter-size "${fixture#*:}" \
        --ptx "$vectors_double_fixture.ptx" --cubin "$vectors_double_fixture.sm_86.cubin" ||
        fail "cuBLAS $kernel PTX/cubin ABI verification failed"
done
reductions_fixture="$REPO_ROOT/cuda/kernels/cublas/reductions"
verify_sha256 "$reductions_fixture.ptx" cf677e5b29bdc8029e0c5c5ac3ea687f863d3d253aa0d218a06ff5c49f445e5f
verify_sha256 "$reductions_fixture.sm_86.cubin" fff57b2022688ecd8411603e2d654bd7dc41588c98d758e63fb471b3da381a2a
for fixture in partial:56 final:40; do
    kernel="nvk_cublas_reduce_f32_${fixture%:*}"
    verify_nvptx_fixture "$reductions_fixture.ptx" "$kernel"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$kernel" --parameter-size "${fixture#*:}" \
        --ptx "$reductions_fixture.ptx" --cubin "$reductions_fixture.sm_86.cubin" ||
        fail "cuBLAS $kernel PTX/cubin ABI verification failed"
done
reductions_double_fixture="$REPO_ROOT/cuda/kernels/cublas/reductions_double"
verify_sha256 "$reductions_double_fixture.ptx" 547699c135362383adddc57f20ec5cf3d1130f8f5ddf2ced1e9c47449f6f6040
verify_sha256 "$reductions_double_fixture.sm_86.cubin" e7163f0b956ca4cdd0fb2c5fbd1025e40a801de6e010db9f5cb597c12727d089
for fixture in partial:56 final:40; do
    kernel="nvk_cublas_reduce_f64_${fixture%:*}"
    verify_nvptx_fixture "$reductions_double_fixture.ptx" "$kernel"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$kernel" --parameter-size "${fixture#*:}" \
        --ptx "$reductions_double_fixture.ptx" --cubin "$reductions_double_fixture.sm_86.cubin" ||
        fail "cuBLAS FP64 reduction PTX/cubin ABI verification failed: $kernel"
done
verify_nvptx_fixture "$REPO_ROOT/cuda/kernels/cublaslt/gemm.ptx" nvk_cublaslt_gemm 8
verify_sha256 "$REPO_ROOT/cuda/kernels/cublaslt/gemm.ptx" \
    d952865e1cc42adac72829600a765f046cbc4b0ac86c481780496eeae69f686c
verify_sha256 "$REPO_ROOT/cuda/kernels/cublaslt/gemm.sm_86.cubin" \
    afba6e888cc7a3ef18426581678d3a42e4cf85122a077e424d109fe7c4dc2e28
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublaslt_gemm --parameter-size 192 \
    --ptx "$REPO_ROOT/cuda/kernels/cublaslt/gemm.ptx" \
    --cubin "$REPO_ROOT/cuda/kernels/cublaslt/gemm.sm_86.cubin" ||
    fail 'cuBLASLt GEMM PTX/cubin ABI verification failed'
verify_nvptx_fixture "$REPO_ROOT/cuda/kernels/cublaslt/gemm_batched_ptrarray.ptx" \
    nvk_cublas_gemm_batched_ptrarray 8
verify_sha256 "$REPO_ROOT/cuda/kernels/cublaslt/gemm_batched_ptrarray.ptx" \
    8f38617163028130ebf63916dbb016e5c0395f8329cd3f6e50d6f71d22406d9e
verify_sha256 "$REPO_ROOT/cuda/kernels/cublaslt/gemm_batched_ptrarray.sm_86.cubin" \
    7cbd7f01c71a574b105b45caab2eeb0c3b11a9e972c62310d7b30b85e6c52221
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublas_gemm_batched_ptrarray --parameter-size 80 \
    --ptx "$REPO_ROOT/cuda/kernels/cublaslt/gemm_batched_ptrarray.ptx" \
    --cubin "$REPO_ROOT/cuda/kernels/cublaslt/gemm_batched_ptrarray.sm_86.cubin" ||
    fail 'batched GEMM PTX/cubin ABI verification failed'
verify_sha256 "$REPO_ROOT/cuda/kernels/cublas/strsm_batched.ptx" \
    ee9a8308001caec9e6e13499fe52e459e1b03e063a8a468ba4fe6f0228b1751b
trsm_fixture="$REPO_ROOT/cuda/kernels/cublas/trsm_typed"
verify_sha256 "$trsm_fixture.ptx" 04a81d7db7f4908162b764bd6d751e975ccb2c074b6c04950f02f1a040c44107
verify_sha256 "$trsm_fixture.sm_86.cubin" b01976b4641cc0d8ef1253d10d534cc9a4ce9cffc4a9029a7c58078d648957f4
for precision in s32 d64 c32 z64; do
    entry="nvk_cublas_trsm_$precision"
    verify_nvptx_fixture "$trsm_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 88 \
        --ptx "$trsm_fixture.ptx" --cubin "$trsm_fixture.sm_86.cubin" ||
        fail "cuBLAS TRSM ABI verification failed: $entry"
done

lu_batched_fixture="$REPO_ROOT/cuda/kernels/cublas/lu_batched"
verify_sha256 "$lu_batched_fixture.ptx" 364c4827f94b228d1a1590a676967152db22c0a7e93d016fb555c23712dea51d
verify_sha256 "$lu_batched_fixture.sm_86.cubin" 3fe9b5a3dfc5b78e9be2c7c453e406c77caa12f2d00954eedb86570bf2be45f4
for precision in s d c z; do
    for operation in getrf getrs; do
        entry="nvk_cublas_${precision}${operation}_batched"
        verify_nvptx_fixture "$lu_batched_fixture.ptx" "$entry" 8
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size 56 \
            --ptx "$lu_batched_fixture.ptx" --cubin "$lu_batched_fixture.sm_86.cubin" ||
            fail "cuBLAS batched LU ABI verification failed: $entry"
    done
done
gels_batched_fixture="$REPO_ROOT/cuda/kernels/cublas/gels_batched"
verify_sha256 "$gels_batched_fixture.ptx" \
    5584f7958e13b7e9062cc081691697a28c926ef564cbc74bb550a4b95bfbd5f9
verify_sha256 "$gels_batched_fixture.sm_86.cubin" \
    d355b12a87a30951560c66327cdf605d50aa26b2ae3890719a7c2cf54ebd8a5f
for precision in s d c z; do
    entry="nvk_cublas_${precision}gels_batched"
    verify_nvptx_fixture "$gels_batched_fixture.ptx" "$entry" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 48 \
        --ptx "$gels_batched_fixture.ptx" \
        --cubin "$gels_batched_fixture.sm_86.cubin" ||
        fail "cuBLAS batched GELS PTX/cubin ABI verification failed: $entry"
done

verify_sha256 "$REPO_ROOT/cuda/kernels/cublas/strsm_batched.sm_86.cubin" \
    0d8b22f37a5b699595827699267e93e8da9ce14a71332391130619db533bb1db
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublas_strsm_batched --parameter-size 56 \
    --ptx "$REPO_ROOT/cuda/kernels/cublas/strsm_batched.ptx" \
    --cubin "$REPO_ROOT/cuda/kernels/cublas/strsm_batched.sm_86.cubin" ||
    fail 'batched STRSM PTX/cubin ABI verification failed'
geqrf_batched_fixture="$REPO_ROOT/cuda/kernels/cublas/geqrf_batched"
verify_sha256 "$geqrf_batched_fixture.ptx" \
    0cdd920907ecf51a3fe651dfcd33f839090ba515600e8ea1ac29c28435e12ee7
verify_sha256 "$geqrf_batched_fixture.sm_86.cubin" \
    0b3c2c0fc6430f7c1dfe335b5d96541777d931ad41400c4029c3c0ad0300aa8d
for precision in s d c z; do
    entry="nvk_cublas_${precision}geqrf_batched"
    verify_nvptx_fixture "$geqrf_batched_fixture.ptx" "$entry" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 32 \
        --ptx "$geqrf_batched_fixture.ptx" \
        --cubin "$geqrf_batched_fixture.sm_86.cubin" ||
        fail "cuBLAS batched GEQRF PTX/cubin ABI verification failed: $entry"
done
double_gemm_fixture="$REPO_ROOT/cuda/kernels/cublas/gemm_double"
verify_sha256 "$double_gemm_fixture.ptx" 1cc55e691cff9e3583684c48651f9b42738799b9ee4cbdee828bd6213f37b9ae
verify_sha256 "$double_gemm_fixture.sm_86.cubin" 2a7c28c3731907e0867af72312c62b4cbe691b890e9629d96d1af41851e9907e
verify_nvptx_fixture "$double_gemm_fixture.ptx" nvk_cublas_gemm_f64
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublas_gemm_f64 --parameter-size 144 \
    --ptx "$double_gemm_fixture.ptx" --cubin "$double_gemm_fixture.sm_86.cubin" ||
    fail 'cuBLAS FP64 GEMM PTX/cubin ABI verification failed'

complex_dot_fixture="$REPO_ROOT/cuda/kernels/cublas/reductions_complex"
verify_sha256 "$complex_dot_fixture.ptx" fe60c01c0e3c9a8deb281077280beacad05b0d5fe6dea2b86081cd1ac844813b
verify_sha256 "$complex_dot_fixture.sm_86.cubin" 1319d11262b6df2a8c340e94992ad0f67530c23c4b5bf3930e2bb2a04bc6b92d
for precision in c32 c64; do
    for spec in partial:48 final:32; do
        entry="nvk_cublas_reduce_${precision}_${spec%%:*}"
        verify_nvptx_fixture "$complex_dot_fixture.ptx" "$entry"
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size "${spec##*:}" \
            --ptx "$complex_dot_fixture.ptx" --cubin "$complex_dot_fixture.sm_86.cubin" ||
            fail "cuBLAS complex dot PTX/cubin ABI verification failed: $entry"
    done
done
complex_gemv_fixture="$REPO_ROOT/cuda/kernels/cublas/gemv_complex"
verify_sha256 "$complex_gemv_fixture.ptx" 6713f9dfdd05780f56da72a5da924a98b01d85147723f17943c77cb3bab66776
verify_sha256 "$complex_gemv_fixture.sm_86.cubin" f835bb032ced9867bfc087803ccdda76aaae7c7f44eea56d0f67f3264761992e
for spec in c32:88 c64:104; do
    entry="nvk_cublas_gemv_${spec%%:*}"
    verify_nvptx_fixture "$complex_gemv_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size "${spec##*:}" \
        --ptx "$complex_gemv_fixture.ptx" --cubin "$complex_gemv_fixture.sm_86.cubin" ||
        fail "cuBLAS complex GEMV PTX/cubin ABI verification failed: $entry"
done
complex_gemm_fixture="$REPO_ROOT/cuda/kernels/cublas/gemm_complex"
verify_sha256 "$complex_gemm_fixture.ptx" dae1c53d3bec7d30c6c307871dd1187f99e68ca32f921f48639cc3a53e0ecb73
verify_sha256 "$complex_gemm_fixture.sm_86.cubin" 10cf4e4e69da82ed8be277112a64273261e68424a660a2e327d626495704c901
for kernel in c32:144 c64:160; do
    entry="nvk_cublas_gemm_${kernel%%:*}"
    verify_nvptx_fixture "$complex_gemm_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size "${kernel#*:}" \
        --ptx "$complex_gemm_fixture.ptx" --cubin "$complex_gemm_fixture.sm_86.cubin" ||
        fail "cuBLAS complex GEMM PTX/cubin ABI verification failed: $entry"
done

conv_fixture="$REPO_ROOT/cuda/kernels/cudnn/conv2d_f32"
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/conv2d_backward_fft_f32.ptx" \
    f3b695fb230758181fef3984ab7647d4efe63d5f493d1edeb9bc823e9aac3519
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/conv2d_backward_fft_f32.sm_86.cubin" \
    271c1dbb5e2279db650df2c8bc17afc51f87e6a118844bc098661f427350a217
sh "$REPO_ROOT/cuda/kernels/cudnn/rebuild-conv2d-backward-fft-f32.sh" --verify ||
    fail 'cuDNN backward FFT PTX/cubin ABI verification failed'

conv_backward_fixture="$REPO_ROOT/cuda/kernels/cudnn/conv2d_backward_f32"
verify_sha256 "$conv_fixture.ptx" ddc2ebb52da6176afecd7cd6a28119d28f71fbca5ba2b862100d93153e3c938f
verify_sha256 "$conv_fixture.sm_86.cubin" 35dedbe6d75a17faa6406f81b950ed94d95b99e650e172ef5e4cd8b569ddf310
verify_sha256 "$conv_backward_fixture.ptx" 4f6700197cf2a1f5f55b192409e08ff1f1c0207be9a6e8bce4fdce719c1e0bf9
verify_sha256 "$conv_backward_fixture.sm_86.cubin" a5f22c6041ac5e629f762989bbd145d7e6f13f336d147ca86650430f0ce35bf4
for fixture in "$conv_fixture" "$conv_backward_fixture"; do
    entry="nvk_cudnn_${fixture##*/}_v2"
    verify_nvptx_fixture "$fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 104 --ptx "$fixture.ptx" --cubin "$fixture.sm_86.cubin" ||
        fail 'cuDNN convolution PTX/cubin ABI verification failed'
    for format in f32 f16 bf16 f16_f32 bf16_f32; do
        entry="nvk_cudnn_${fixture##*/}"
        entry="${entry%_f32}_${format}_v3"
        verify_nvptx_fixture "$fixture.ptx" "$entry"
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size 152 --ptx "$fixture.ptx" --cubin "$fixture.sm_86.cubin" ||
            fail "cuDNN convolution $entry PTX/cubin ABI verification failed"
    done
done
conv3d_fixture="$REPO_ROOT/cuda/kernels/cudnn/conv3d"
verify_sha256 "$conv3d_fixture.ptx" cae8a3963489873c69d63e2c84cc5be71ae95bf5cd81115c75a8e3e5e739101f
verify_sha256 "$conv3d_fixture.sm_86.cubin" b4d480ae64adf1490aba5cd5f18b50f89457347fb56ca9d65b59f71d2bfb0f39
for direction in fwd dx dw; do
    for format in f32 f16 bf16 f16_f32 bf16_f32; do
        entry="nvk_cudnn_conv3d_${direction}_${format}"
        verify_nvptx_fixture "$conv3d_fixture.ptx" "$entry"
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size 200 --ptx "$conv3d_fixture.ptx" \
            --cubin "$conv3d_fixture.sm_86.cubin" ||
            fail "cuDNN convolution $entry PTX/cubin ABI verification failed"
    done
done
conv_bias_fixture="$REPO_ROOT/cuda/kernels/cudnn/conv_bias"
verify_nvptx_fixture "$conv_bias_fixture.ptx" nvk_cudnn_conv_bias_backward
verify_sha256 "$conv_bias_fixture.ptx" 7d9705ea9ff8f030b74ac422b42bf450d14856b3ec18cf55d6074f225576c11e
verify_sha256 "$conv_bias_fixture.sm_86.cubin" 14811b3f421f030fd2aba4e24f117aa78429f189996cc4378a8cbf0b62b21ee5
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_conv_bias_backward --parameter-size 72 \
    --ptx "$conv_bias_fixture.ptx" --cubin "$conv_bias_fixture.sm_86.cubin" ||
    fail 'cuDNN bias gradient PTX/cubin ABI verification failed'
softmax_fixture="$REPO_ROOT/cuda/kernels/cudnn/softmax_f32"
verify_nvptx_fixture "$softmax_fixture.ptx" nvk_cudnn_softmax_v2
verify_nvptx_fixture "$softmax_fixture.ptx" nvk_cudnn_graph_softmax_fwd_v1
verify_nvptx_fixture "$softmax_fixture.ptx" nvk_cudnn_graph_softmax_sink_fwd_v1
verify_sha256 "$softmax_fixture.ptx" 56bfa5842e3d8324b5b115e50e6718f2fe2efde60da5e6af52dd106573a10d97
verify_sha256 "$softmax_fixture.sm_86.cubin" 62bbe934e2f82018a49eca5714f460ed2de4013f0e62fc221f874708818460ee
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_softmax_v2 --parameter-size 160 \
    --ptx "$softmax_fixture.ptx" --cubin "$softmax_fixture.sm_86.cubin" ||
    fail 'cuDNN softmax PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_graph_softmax_fwd_v1 --parameter-size 232 \
    --ptx "$softmax_fixture.ptx" --cubin "$softmax_fixture.sm_86.cubin" ||
    fail 'cuDNN graph softmax PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_graph_softmax_sink_fwd_v1 --parameter-size 248 \
    --ptx "$softmax_fixture.ptx" --cubin "$softmax_fixture.sm_86.cubin" ||
    fail 'cuDNN graph softmax sink PTX/cubin ABI verification failed'
verify_nvptx_fixture "$REPO_ROOT/cuda/kernels/cudnn/pooling_f32.ptx" \
    nvk_cudnn_pooling_f32
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/pooling_f32.ptx" \
    6debfb44b1691acccd480a7616d1a34a6ffd4c53d78fd59fd61d803af6809a1f
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/pooling_f32.sm_86.cubin" \
    9fc5767e7d60ac52db20ae404fd31bd4980f2815ad45145a7357fd6f4ec7bd19
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_pooling_f32 --parameter-size 168 \
    --ptx "$REPO_ROOT/cuda/kernels/cudnn/pooling_f32.ptx" \
    --cubin "$REPO_ROOT/cuda/kernels/cudnn/pooling_f32.sm_86.cubin" ||
    fail 'cuDNN pooling PTX/cubin ABI verification failed'
resample_fixture="$REPO_ROOT/cuda/kernels/cudnn/resample_f32"
verify_nvptx_fixture "$resample_fixture.ptx" nvk_cudnn_resample_f32
verify_sha256 "$resample_fixture.ptx" 36639fef9949810d6ffa2a6bf084609aadb13a33165008556c1e1739ca6a4514
verify_sha256 "$resample_fixture.sm_86.cubin" 2cc374bc9b60b4f6aa1beca0a0bd1c683bd9b3adea12a970781a45aa9b7616d9
for format in f32 f16 bf16; do
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cudnn_resample_$format" --parameter-size 200 \
        --ptx "$resample_fixture.ptx" --cubin "$resample_fixture.sm_86.cubin" ||
        fail "cuDNN Resample $format PTX/cubin ABI verification failed"
done

resample3d_fixture="$REPO_ROOT/cuda/kernels/cudnn/resample3d_f32"
verify_nvptx_fixture "$resample3d_fixture.ptx" nvk_cudnn_resample3d_f32
verify_sha256 "$resample3d_fixture.ptx" 9b9b15f4760ef5322da47cbf24f3ae1b80d66a33182ff12ff61298b946c77976
verify_sha256 "$resample3d_fixture.sm_86.cubin" dfb3735f78098796343c152357b9f8eaa75add6de1becc1480682cfdf83a8f37
for format in f32 f16 bf16; do
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cudnn_resample3d_$format" --parameter-size 240 \
        --ptx "$resample3d_fixture.ptx" --cubin "$resample3d_fixture.sm_86.cubin" ||
        fail "cuDNN volumetric Resample $format PTX/cubin ABI verification failed"
done

bn_fixture="$REPO_ROOT/cuda/kernels/cudnn/batchnorm_inference_f32"
verify_sha256 "$bn_fixture.ptx" 069269f6b56a66455506eb9fadc84dfacd2f5d2e11e6354d09bbc5b39f9c674a
verify_sha256 "$bn_fixture.sm_86.cubin" a3342c934da48b8865630df805c90f3932a2935752de606a5a6dc83b446ecf80
for bn_entry in nvk_cudnn_batchnorm_inference_f32 \
                nvk_cudnn_batchnorm_inference_f16_v1 \
                nvk_cudnn_batchnorm_inference_bf16_v1; do
    verify_nvptx_fixture "$bn_fixture.ptx" "$bn_entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$bn_entry" --parameter-size 128 \
        --ptx "$bn_fixture.ptx" --cubin "$bn_fixture.sm_86.cubin" ||
        fail "cuDNN BatchNorm inference PTX/cubin ABI verification failed: $bn_entry"
done

bn_training_fixture="$REPO_ROOT/cuda/kernels/cudnn/batchnorm_training_f32"
verify_sha256 "$bn_training_fixture.ptx" ea15f63eb22e5d692a4dfc09407c92df423dcd7a422819b490bc869d6f86bda6
verify_sha256 "$bn_training_fixture.sm_86.cubin" 6262bb5c40cc680b202048d01f3b812c03da2b0848fd6fb7526b150b9316d8a1
for bn_training_entry in nvk_cudnn_batchnorm_training_f32_v4 \
                         nvk_cudnn_batchnorm_training_f16_v1 \
                         nvk_cudnn_batchnorm_training_bf16_v1; do
    verify_nvptx_fixture "$bn_training_fixture.ptx" "$bn_training_entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$bn_training_entry" --parameter-size 280 \
        --ptx "$bn_training_fixture.ptx" --cubin "$bn_training_fixture.sm_86.cubin" ||
        fail "cuDNN batchnorm training PTX/cubin ABI verification failed: $bn_training_entry"
done
bn_graph_fixture="$REPO_ROOT/cuda/kernels/cudnn/batchnorm_graph_f32"
verify_nvptx_fixture "$bn_graph_fixture.ptx" nvk_cudnn_batchnorm_graph_f32
verify_sha256 "$bn_graph_fixture.ptx" 6815da8006e0cebb2f49d8dca4d1b3bc236d5541aca6c34d5d090b202231745e
verify_sha256 "$bn_graph_fixture.sm_86.cubin" 6f5745e4d944e1819bf959f3d9eb97cef58c95aab9a3ce476ad178d1899aa15b
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_batchnorm_graph_f32 --parameter-size 128 \
    --ptx "$bn_graph_fixture.ptx" --cubin "$bn_graph_fixture.sm_86.cubin" ||
    fail 'cuDNN batchnorm graph PTX/cubin ABI verification failed'

norm_fixture="$REPO_ROOT/cuda/kernels/cudnn/norm_forward"
verify_nvptx_fixture "$norm_fixture.ptx" nvk_cudnn_norm_forward
verify_sha256 "$norm_fixture.ptx" \
    088ee7bd4b6a0218d22778275be003dc031dc993607f870d4b1ba4d9320ee3b6
verify_sha256 "$norm_fixture.sm_86.cubin" \
    78afa65c30c6c87f84b4c4ecb70688c96613146c1506390aa6cd7459b4ad8deb
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_norm_forward --parameter-size 352 \
    --ptx "$norm_fixture.ptx" --cubin "$norm_fixture.sm_86.cubin" ||
    fail 'cuDNN norm forward PTX/cubin ABI verification failed'

norm_backward_fixture="$REPO_ROOT/cuda/kernels/cudnn/norm_backward"
verify_nvptx_fixture "$norm_backward_fixture.ptx" nvk_cudnn_norm_backward_data 7
verify_nvptx_fixture "$norm_backward_fixture.ptx" nvk_cudnn_norm_backward_affine 7
grep -Fqx '.version 7.1' "$norm_backward_fixture.ptx" ||
    fail 'cuDNN norm backward PTX fixture version changed'
verify_sha256 "$norm_backward_fixture.cu" \
    c1addf38de42816d8bd0245dd777528ebf4dfcf0f8a0ef6db73ebf204d8fe966
verify_sha256 "$norm_backward_fixture.ptx" \
    2839aa84d5775486f76bcfd6c083943091292d6a57c5cf6ed66591f01773a133
verify_sha256 "$norm_backward_fixture.sm_86.cubin" \
    cb25f857869bf038a12951cb17fc6149643a39c47c1e5307b8c39dc44e508e68
verify_sha256 "${norm_backward_fixture}_abi.h" \
    4e08d4c1b1f5614a1cc55fb8405afdf302c76ad0091b9f9ae71d2832f5f8ee56
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/rebuild-norm-backward.sh" \
    5a47cc34aec7fd345e83f8a0759548996485b5513293b9562fbc20a2088cfbc4
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_norm_backward_data --parameter-size 456 \
    --ptx "$norm_backward_fixture.ptx" --cubin "$norm_backward_fixture.sm_86.cubin" ||
    fail 'cuDNN norm backward data PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_norm_backward_affine --parameter-size 456 \
    --ptx "$norm_backward_fixture.ptx" --cubin "$norm_backward_fixture.sm_86.cubin" ||
    fail 'cuDNN norm backward affine PTX/cubin ABI verification failed'

sdpa_fixture="$REPO_ROOT/cuda/kernels/cudnn/sdpa_forward"
verify_nvptx_fixture "$sdpa_fixture.ptx" nvk_cudnn_sdpa_forward
verify_nvptx_fixture "$sdpa_fixture.ptx" nvk_cudnn_sdpa_forward_bias_v1
verify_nvptx_fixture "$sdpa_fixture.ptx" nvk_cudnn_sdpa_forward_sink_v1
grep -Fqx '.version 7.1' "$sdpa_fixture.ptx" ||
    fail 'cuDNN SDPA PTX fixture version changed'
verify_sha256 "${sdpa_fixture}.cu" \
    748c1b31104f878269bfdfec00baebaa97232e0b4a3620170cd4a994ec10c552
verify_sha256 "${sdpa_fixture}.ptx" \
    22125176472650bd88b7040cf7a94324f051fc1b9833e8f8edc43890fd9b03e9
verify_sha256 "${sdpa_fixture}.sm_86.cubin" \
    9d27367d7f50dbbad6f41c2a595a3027ae57d75516c7094a4f2f59a8710fd173
verify_sha256 "${sdpa_fixture}_abi.h" \
    6186b2286a3244383cd067a53da3bc98dfe275feedc150c7b4c51bb3f80377a9
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/rebuild-sdpa-forward.sh" \
    672addfad2c844725fd4ede90e775e80270fa113dbf60e97ab4321d1c1984869
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_sdpa_forward --parameter-size 576 \
    --ptx "$sdpa_fixture.ptx" --cubin "$sdpa_fixture.sm_86.cubin" ||
    fail 'cuDNN SDPA PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_sdpa_forward_bias_v1 --parameter-size 624 \
    --ptx "$sdpa_fixture.ptx" --cubin "$sdpa_fixture.sm_86.cubin" ||
    fail 'cuDNN SDPA bias forward PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_sdpa_forward_sink_v1 --parameter-size 640 \
    --ptx "$sdpa_fixture.ptx" --cubin "$sdpa_fixture.sm_86.cubin" ||
    fail 'cuDNN SDPA sink forward PTX/cubin ABI verification failed'


sdpa_backward_fixture="$REPO_ROOT/cuda/kernels/cudnn/sdpa_backward"
grep -Fqx '.version 7.1' "$sdpa_backward_fixture.ptx" ||
    fail 'cuDNN SDPA backward PTX fixture version changed'
verify_sha256 "$REPO_ROOT/cuda/kernels/philox4x32.h" \
    6fcf360b96937075c35ba4cfb7f5267b0d0807822e18d34009e33d5d52c1bab6
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/sdpa_device.h" \
    a9f5367c823c37858c5c3c15abf5e3ebe4969447b9ce06229548a8b41ddf1634
verify_sha256 "${sdpa_backward_fixture}.cu" \
    dd0922806d9843b14b76b04a428f6a5b0013aed27ab2175362d085f749e0a3fa
verify_sha256 "${sdpa_backward_fixture}.ptx" \
    f7d56ac4c8b5008e4056f116e5aa7c0707d5000b5cdb370be95632658495c445
verify_sha256 "${sdpa_backward_fixture}.sm_86.cubin" \
    6d49ab5d498c7802d29eee9135ab77a37c934082a817698a2ed024332b9a5a7d
verify_sha256 "${sdpa_backward_fixture}_abi.h" \
    b32bc59a650ec0200b7bf9f3a7a691a8e8afe6c9f1204b8658fd9721b092a067
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/rebuild-sdpa-backward.sh" \
    cc1074f6071dc3aece2415a35792821a93fa4ab536a20f6e346a96ec378d7487
for gradient in q k v; do
    entry="nvk_cudnn_sdpa_backward_$gradient"
    verify_nvptx_fixture "$sdpa_backward_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 832 \
        --ptx "$sdpa_backward_fixture.ptx" --cubin "$sdpa_backward_fixture.sm_86.cubin" ||
        fail "cuDNN SDPA backward PTX/cubin ABI verification failed: $entry"
done
for gradient in q_bias k_bias v_bias dbias; do
    entry="nvk_cudnn_sdpa_backward_${gradient}_v1"
    verify_nvptx_fixture "$sdpa_backward_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 952 \
        --ptx "$sdpa_backward_fixture.ptx" --cubin "$sdpa_backward_fixture.sm_86.cubin" ||
        fail "cuDNN SDPA bias backward PTX/cubin ABI verification failed: $entry"
done
verify_nvptx_fixture "$sdpa_backward_fixture.ptx" nvk_cudnn_sdpa_backward_dsink_v1
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_sdpa_backward_dsink_v1 --parameter-size 992 \
    --ptx "$sdpa_backward_fixture.ptx" --cubin "$sdpa_backward_fixture.sm_86.cubin" ||
    fail 'cuDNN SDPA sink backward PTX/cubin ABI verification failed'

verify_nvptx_fixture "$REPO_ROOT/cuda/kernels/cudnn/activation_f32.ptx" \
    nvk_cudnn_activation_v3 7
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/activation_f32.ptx" \
    773b199c3414c468477a264db267eecd5f77d3efff9f0aae14077307962274a9
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/activation_f32.sm_86.cubin" \
    37e1a22d852310427656965f095fb7c76029d07b380241919c683dc5335f6e02
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_activation_v3 --parameter-size 144 \
    --ptx "$REPO_ROOT/cuda/kernels/cudnn/activation_f32.ptx" \
    --cubin "$REPO_ROOT/cuda/kernels/cudnn/activation_f32.sm_86.cubin" ||
    fail 'cuDNN activation PTX/cubin ABI verification failed'

transform_fixture="$REPO_ROOT/cuda/kernels/cudnn/transform_tensor_f32"
verify_nvptx_fixture "$transform_fixture.ptx" nvk_cudnn_transform_tensor_v1
verify_sha256 "$transform_fixture.ptx" e9be3db585315e153f5c8feae4d2b051e6421b6581d9c5b24902eec73cd68768
verify_sha256 "$transform_fixture.sm_86.cubin" e418b7b2b0bc9f60888eaab47c8f60c22237211c2e52c0ab572b9a271e3e2ce1
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_transform_tensor_v1 --parameter-size 80 \
    --ptx "$transform_fixture.ptx" --cubin "$transform_fixture.sm_86.cubin" ||
    fail 'cuDNN tensor transform PTX/cubin ABI verification failed'

im2col_fixture="$REPO_ROOT/cuda/kernels/cudnn/im2col_f32"
verify_nvptx_fixture "$im2col_fixture.ptx" nvk_cudnn_im2col_f32_v1
verify_sha256 "$im2col_fixture.ptx" d142329369582575e6d7597f8f0a82cbdc6038273bb8ef3987aa06d3315513e9
verify_sha256 "$im2col_fixture.sm_86.cubin" 5100a0df2864dd2ecdac33694d8c4e3459ca1be98d87ec3501d2e4105d52a046
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_im2col_f32_v1 --parameter-size 96 \
    --ptx "$im2col_fixture.ptx" --cubin "$im2col_fixture.sm_86.cubin" ||
    fail 'cuDNN im2col PTX/cubin ABI verification failed'

spatial_fixture="$REPO_ROOT/cuda/kernels/cudnn/spatial_transformer_f32"
verify_sha256 "$spatial_fixture.ptx" ea307e016964b7b5cb74ec77b6199ec82a6da224dfbb274e1d18e3c7483212a3
verify_sha256 "$spatial_fixture.sm_86.cubin" a2ceea81ff517dc720adc3469203a6c8b083ac0ee6306770b8bfbe7e8127fcc0
for spec in grid_forward:32 grid_backward:32 sampler_forward:80 sampler_backward_init:120 sampler_backward:120; do
    entry="nvk_cudnn_st_${spec%%:*}_f32_v1"
    verify_nvptx_fixture "$spatial_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size "${spec##*:}" \
        --ptx "$spatial_fixture.ptx" --cubin "$spatial_fixture.sm_86.cubin" ||
        fail "cuDNN spatial transformer PTX/cubin ABI verification failed: $entry"
done

gnn_fixture="$REPO_ROOT/cuda/kernels/cudnn/gnn_agg_simple_f32"
verify_sha256 "$gnn_fixture.ptx" 11de869e470ada94f8df762c2f1fd319925e638486758803b1208e18a84f55a2
verify_sha256 "$gnn_fixture.sm_86.cubin" b7327cda436b06317cb2597d6c750b3caa76978ac28523df665b0fabc769cc52
for direction in forward backward; do
    entry="nvk_cudnn_gnn_agg_simple_${direction}_f32_v1"
    verify_nvptx_fixture "$gnn_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 144 \
        --ptx "$gnn_fixture.ptx" --cubin "$gnn_fixture.sm_86.cubin" ||
        fail "cuDNN GNN PTX/cubin ABI verification failed: $entry"
done

ctc_fixture="$REPO_ROOT/cuda/kernels/cudnn/ctc_f32"
verify_sha256 "$ctc_fixture.ptx" a7c42f1060ffdfe2f3e2d36915d9f8afacb05f2353379a8ea60a7d47e1b58f06
verify_sha256 "$ctc_fixture.sm_86.cubin" b12bca70cb3ae671f310d7d706b04f6fa912673fe550c3c974498d5505807db6
for spec in preprocess:32 loss:96; do
    entry="nvk_cudnn_ctc_${spec%%:*}_f32_v1"
    verify_nvptx_fixture "$ctc_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size "${spec##*:}" \
        --ptx "$ctc_fixture.ptx" --cubin "$ctc_fixture.sm_86.cubin" ||
        fail "cuDNN CTC PTX/cubin ABI verification failed: $entry"
done

causal_fixture="$REPO_ROOT/cuda/kernels/cudnn/causal_conv1d_f32"
verify_sha256 "$causal_fixture.ptx" 7f064ae0d86e653ea3127f40e120bc3c5b9e87c9d3e79d751f099aace32c90ec
verify_sha256 "$causal_fixture.sm_86.cubin" 3cf3da161b3371d76b30939f87d265f517c77e56d588792b4d2007c6a46ce2c9
for kernel in forward backward_dx backward_dweight backward_dbias; do
    entry="nvk_cudnn_causal_conv1d_${kernel}_f32_v1"
    verify_nvptx_fixture "$causal_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 88 \
        --ptx "$causal_fixture.ptx" --cubin "$causal_fixture.sm_86.cubin" ||
        fail "cuDNN causal convolution PTX/cubin ABI verification failed: $entry"
done

nwh_causal_fixture="$REPO_ROOT/cuda/kernels/cudnn/causal_conv1d_nwh_f32"
verify_sha256 "$nwh_causal_fixture.ptx" d277bbbd8a7a2f3ef3bf9f2fa60b5037e4d1eb75f145df95645400df25745a96
verify_sha256 "$nwh_causal_fixture.sm_86.cubin" 4e1e48dad57c3c9e5a4e46ab27270844f9c7c0d145a58b9b7a8180d93b4dbf8a
python3 "$REPO_ROOT/cuda/kernels/cudnn/verify_causal_conv1d_nwh_no_stack.py" \
    --ptx "$nwh_causal_fixture.ptx" --cubin "$nwh_causal_fixture.sm_86.cubin" ||
    fail 'cuDNN causal NWH convolution PTX/cubin verification failed'

rnn_fixture="$REPO_ROOT/cuda/kernels/cudnn/rnn_lstm_f32"
rnn_backward_fixture="$REPO_ROOT/cuda/kernels/cudnn/rnn_lstm_backward_f32"
verify_sha256 "$rnn_fixture.ptx" deab2b1124472f03af6866fb2192f4989c3dc99a5202bb68bd28efba59896da7
verify_sha256 "$rnn_fixture.sm_86.cubin" 2263e86ffbd21ad1a69ec5aec46944f2b24daa3b1b39e8d6295dcd37965d1061
verify_sha256 "$rnn_backward_fixture.ptx" 30b6fb831c87cd3720b5f43297c3a4f00035e44303d5f87111ade33c1b43c284
verify_sha256 "$rnn_backward_fixture.sm_86.cubin" dea47163ced3202abc8ec1e387c7d16aab5591a82baad3fd0371c560d6f9e863
if grep -Eq '(^|[[:space:]])\.local([[:space:]]|$)|%SP([^[:alnum:]_]|$)' \
        "$rnn_fixture.ptx" "$rnn_backward_fixture.ptx"; then
    fail 'cuDNN RNN LSTM PTX has unsupported local stack storage'
fi
for spec in init_f32_v1:80 step_f32_v2:128 init_reserve_f32_v1:72; do
    entry="nvk_cudnn_rnn_lstm_${spec%%:*}"
    verify_nvptx_fixture "$rnn_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size "${spec##*:}" \
        --ptx "$rnn_fixture.ptx" --cubin "$rnn_fixture.sm_86.cubin" ||
        fail "cuDNN RNN LSTM PTX/cubin ABI verification failed: $entry"
done

for spec in init:56 gate:88 recurrent:64 input:56 finish:72 wgrad:88; do
    entry="nvk_cudnn_rnn_lstm_backward_${spec%%:*}_f32_v1"
    verify_nvptx_fixture "$rnn_backward_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size "${spec##*:}" \
        --ptx "$rnn_backward_fixture.ptx" --cubin "$rnn_backward_fixture.sm_86.cubin" ||
        fail "cuDNN RNN LSTM backward PTX/cubin ABI verification failed: $entry"
done

fft_causal_fixture="$REPO_ROOT/cuda/kernels/cudnn/fft_causal_conv1d_f32"
verify_sha256 "$fft_causal_fixture.ptx" f3d5e7583943aabe13f6fd28c7c74c4fcbd793a66e79037d8042faad94c70c10
verify_sha256 "$fft_causal_fixture.sm_86.cubin" f1bfa6bbf6659110b7fc59ae53247af867ac26ad25a205d42e7b789ef2231468
python3 "$REPO_ROOT/cuda/kernels/cudnn/verify_fft_causal_conv1d_f32_cubin.py" \
    --ptx "$fft_causal_fixture.ptx" --cubin "$fft_causal_fixture.sm_86.cubin" ||
    fail 'cuDNN FFT causal Conv1d ABI verification failed'

fft_causal_backward_fixture="$REPO_ROOT/cuda/kernels/cudnn/fft_causal_conv1d_backward_f32"
verify_sha256 "$fft_causal_backward_fixture.ptx" 1a025eb5b1c666333738d5d980d62c32a0da53163b213298b9a74ecec97b816e
verify_sha256 "$fft_causal_backward_fixture.sm_86.cubin" be6b1fd69b50817301f1e6d6b066d6d3bb1281df01c39c05a554acc2904f486a
python3 "$REPO_ROOT/cuda/kernels/cudnn/verify_fft_causal_conv1d_backward_f32_cubin.py" \
    --ptx "$fft_causal_backward_fixture.ptx" --cubin "$fft_causal_backward_fixture.sm_86.cubin" ||
    fail 'cuDNN FFT causal Conv1d backward ABI verification failed'

longfft_causal_fixture="$REPO_ROOT/cuda/kernels/cudnn/longfft_causal_conv1d_f32"
verify_sha256 "$longfft_causal_fixture.ptx" 5cbaaf39f4405eadd4f45714a056af82a8bfe4edc3533b152b2d8d5fc737ae21
verify_sha256 "$longfft_causal_fixture.sm_86.cubin" 9717f216494ff70e33a96f67cbdf270dc730b6ac2b1d0266f49394314500746c
python3 "$REPO_ROOT/cuda/kernels/cudnn/verify_longfft_causal_conv1d_f32_cubin.py" \
    --ptx "$longfft_causal_fixture.ptx" --cubin "$longfft_causal_fixture.sm_86.cubin" ||
    fail 'cuDNN LongFFT causal Conv1d ABI verification failed'

sh "$REPO_ROOT/cuda/kernels/cudnn/verify_bn_finalize_f32.sh" ||
    fail 'cuDNN FusedOps BN finalize PTX/cubin ABI verification failed'

b2b_fixture="$REPO_ROOT/cuda/kernels/cudnn/b2b_causal_conv1d_f32"
verify_sha256 "$b2b_fixture.ptx" 029b38dd55366dcd04dc7968f6aecd2ae059a86cdf48ae6cfd99920457275576
verify_sha256 "$b2b_fixture.sm_86.cubin" d7272e8584174030442ee7d811453a3f4cba435af632ea1e3d6dc92b6476f47f
for precision in f32 f64 16bit; do
    entry="nvk_cudnn_b2b_causal_conv1d_forward_${precision}_v1"
    verify_nvptx_fixture "$b2b_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 72 \
        --ptx "$b2b_fixture.ptx" --cubin "$b2b_fixture.sm_86.cubin" ||
        fail "cuDNN B2B causal Conv1d ABI verification failed: $entry"
done
for precision in f32 f64; do
    for pass in prepare_gradients propagate_mixer input_gradient parameter_gradients; do
        entry="nvk_cudnn_b2b_${pass}_${precision}"
        verify_nvptx_fixture "$b2b_fixture.ptx" "$entry"
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size 120 \
            --ptx "$b2b_fixture.ptx" --cubin "$b2b_fixture.sm_86.cubin" ||
            fail "cuDNN B2B causal Conv1d ABI verification failed: $entry"
    done
done

tanh_fixture="$REPO_ROOT/cuda/kernels/cudnn/rnn_tanh_f32"
verify_sha256 "$tanh_fixture.ptx" 73ff84758985ab1a5a334b272623d66d5db6c2e98f3b4a4a1a852e8d32d25cfb
verify_sha256 "$tanh_fixture.sm_86.cubin" d42bba64884bd7bd87437b719731387214e15d507bdaa43da3ed953400b719bd
python3 "$REPO_ROOT/cuda/kernels/cudnn/verify_rnn_tanh_f32_cubin.py" \
    --ptx "$tanh_fixture.ptx" --cubin "$tanh_fixture.sm_86.cubin" ||
    fail 'cuDNN TANH RNN PTX/cubin ABI verification failed'

gat_fixture="$REPO_ROOT/cuda/kernels/cudnn/gnn_mha_gat_f32"
verify_sha256 "$gat_fixture.ptx" d2869cc136df21e8387c948695c2c213040b706c194f010b8224a1473fbb49a3
verify_sha256 "$gat_fixture.sm_86.cubin" 12c66493705256a11affec2ce8f30c40117c36bb2d0f5ce65c4c0151d4ac8d98
for pass in scores output; do
    entry="nvk_cudnn_gnn_mha_gat_${pass}_f32_v1"
    verify_nvptx_fixture "$gat_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 136 \
        --ptx "$gat_fixture.ptx" --cubin "$gat_fixture.sm_86.cubin" ||
        fail "cuDNN GNN GAT PTX/cubin ABI verification failed: $entry"
done

gat_backward_fixture="$REPO_ROOT/cuda/kernels/cudnn/gnn_mha_gat_backward_f32"
verify_sha256 "$gat_backward_fixture.ptx" ee6ce1adf669cb5dcb1493ff44f570784bb16fd67a14c4a87d2636ae44a9f796
verify_sha256 "$gat_backward_fixture.sm_86.cubin" ace2c5f4977951627300c6f7000bf667a41ba4c56ac6139a0d4f6a40b908f683
for pass in zero scores features reduce_source reduce_weights; do
    entry="nvk_cudnn_gnn_mha_gat_backward_${pass}_f32_v1"
    verify_nvptx_fixture "$gat_backward_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 248 \
        --ptx "$gat_backward_fixture.ptx" --cubin "$gat_backward_fixture.sm_86.cubin" ||
        fail "cuDNN GAT backward PTX/cubin ABI verification failed: $entry"
done

gat_v2_fixture="$REPO_ROOT/cuda/kernels/cudnn/gnn_mha_gat_v2_f32"
verify_sha256 "$gat_v2_fixture.ptx" 9bd461446c36f699348b6c2b0a6d834f636177ca7362175fdc108d51b8e9a86c
verify_sha256 "$gat_v2_fixture.sm_86.cubin" 1b0c16d2574a3021f286dbfe6c6dac8214aabba72e7ff40291e34d7945eb04c6
for pass in scores output; do
    entry="nvk_cudnn_gnn_mha_gat_v2_${pass}_f32_v1"
    verify_nvptx_fixture "$gat_v2_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 144 \
        --ptx "$gat_v2_fixture.ptx" --cubin "$gat_v2_fixture.sm_86.cubin" ||
        fail "cuDNN GNN GATv2 PTX/cubin ABI verification failed: $entry"
done

gat_v2_backward_fixture="$REPO_ROOT/cuda/kernels/cudnn/gnn_mha_gat_v2_backward_f32"
verify_sha256 "$gat_v2_backward_fixture.ptx" 2eea68873ee6bc80d5047483e21ab8467528689f5e1dea8640db0009511f394d
verify_sha256 "$gat_v2_backward_fixture.sm_86.cubin" 5d05fd5126825a5df8a730cb4a6b5311d8c78c22e7532765923024a6ada73267
for pass in zero scores features reduce_source reduce_weights; do
    entry="nvk_cudnn_gnn_mha_gat_v2_backward_${pass}_f32_v1"
    verify_nvptx_fixture "$gat_v2_backward_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 248 \
        --ptx "$gat_v2_backward_fixture.ptx" --cubin "$gat_v2_backward_fixture.sm_86.cubin" ||
        fail "cuDNN GNN GATv2 backward ABI verification failed: $entry"
done

mha_training_fixture="$REPO_ROOT/cuda/kernels/cudnn/mha_training_f32"
verify_sha256 "$mha_training_fixture.ptx" 2a16123cd3524fbfb710155af921f9611ce0878563728b4d934d40dac1aba00a
verify_sha256 "$mha_training_fixture.sm_86.cubin" 21a3ccda1a494b3256e000595a5a7f7519e905946b8ead435005e5df601bf224
for pass in project_kv forward output bwd_query bwd_kv bwd_reduce_q bwd_reduce_k bwd_reduce_v bwd_weights; do
    entry="nvk_cudnn_mha_train_${pass}_v2"
    verify_nvptx_fixture "$mha_training_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 320 \
        --ptx "$mha_training_fixture.ptx" --cubin "$mha_training_fixture.sm_86.cubin" ||
        fail "cuDNN legacy MHA training ABI verification failed: $entry"
done

attn_fixture="$REPO_ROOT/cuda/kernels/cudnn/multihead_attn_f32"
verify_sha256 "$attn_fixture.ptx" bd6d9cea331baf83ad403725573c51be3c637cff3c2fe83d466cb933df73360a
verify_sha256 "$attn_fixture.sm_86.cubin" b7bcd0bf78e4462100a514ba4cfecdc96046decc67882200b3ebc76b5d20d139
verify_nvptx_fixture "$attn_fixture.ptx" nvk_cudnn_attn_f32_forward_v1
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_attn_f32_forward_v1 --parameter-size 344 \
    --ptx "$attn_fixture.ptx" --cubin "$attn_fixture.sm_86.cubin" ||
    fail 'cuDNN legacy MHA PTX/cubin ABI verification failed'

lrn_fixture="$REPO_ROOT/cuda/kernels/cudnn/lrn_f32"
verify_sha256 "$lrn_fixture.ptx" ea7a195e1c86a5e381c86a8271e59d0542067d657eb95880626af101055d1c9d
verify_sha256 "$lrn_fixture.sm_86.cubin" 892a507428a04497bc7c2f65a15452d8e5664b91cebfd93b9896d20344a3045c
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_lrn_f32 --parameter-size 144 \
    --ptx "$lrn_fixture.ptx" --cubin "$lrn_fixture.sm_86.cubin" ||
    fail 'cuDNN LRN PTX/cubin ABI verification failed'

reduce_fixture="$REPO_ROOT/cuda/kernels/cudnn/reduce_f32"
verify_sha256 "$reduce_fixture.ptx" 6042dd5172f57807c130e3164cf97d7774bd2fce25809b855d69940f57a95328
verify_sha256 "$reduce_fixture.sm_86.cubin" ffa97a60de0d78d8927b168c2181d1cd5e5b9134dda778f49f54402e93395803
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_reduce_f32_v3 --parameter-size 160 \
    --ptx "$reduce_fixture.ptx" --cubin "$reduce_fixture.sm_86.cubin" ||
    fail 'cuDNN reduce PTX/cubin ABI verification failed'

dropout_fixture="$REPO_ROOT/cuda/kernels/cudnn/dropout_f32"
verify_sha256 "$dropout_fixture.ptx" 3b75d8639f8b79ebe0842e1eb677a9be650aec9df066c9a9e62cfe6faa22ed44
verify_sha256 "$dropout_fixture.sm_86.cubin" 2dc9b676786d59818195973070b679ceb57a090ba1a518fcbdcf73cc2e1432c4
for phase in forward backward; do
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cudnn_dropout_${phase}_f32_v1" --parameter-size 136 \
        --ptx "$dropout_fixture.ptx" --cubin "$dropout_fixture.sm_86.cubin" ||
        fail "cuDNN dropout $phase PTX/cubin ABI verification failed"
done

pointwise_fixture="$REPO_ROOT/cuda/kernels/cudnn/pointwise_f32"
verify_nvptx_fixture "$pointwise_fixture.ptx" nvk_cudnn_pointwise_f32
verify_nvptx_fixture "$pointwise_fixture.ptx" nvk_cudnn_pointwise_strided_v3
verify_nvptx_fixture "$pointwise_fixture.ptx" nvk_cudnn_pointwise_strided_value_v1
verify_nvptx_fixture "$pointwise_fixture.ptx" nvk_cudnn_pointwise_predicate_v1
verify_nvptx_fixture "$pointwise_fixture.ptx" nvk_cudnn_pointwise_softmax_v1
verify_nvptx_fixture "$pointwise_fixture.ptx" nvk_cudnn_rng_bernoulli_v1
verify_sha256 "$pointwise_fixture.cu" 731fbac1d948178726b663eefa036a413bb27f08b5d31f7de0f8a4107166158a
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/pointwise_abi.h" be45b8cdd16245665fb51942c6538c615db53499b1b1eed9445393b927d610a8
verify_sha256 "$pointwise_fixture.ptx" 7f7215322819a0de05f9ab452075a557f9dcee2a40c653a732d1e273a7f63b7a
verify_sha256 "$pointwise_fixture.sm_86.cubin" 969c076de076800623e75c2176f67f781b5fde1f07cdae61e734d6e5611f8ac2
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_pointwise_strided_v3 --parameter-size 160 \
    --ptx "$pointwise_fixture.ptx" --cubin "$pointwise_fixture.sm_86.cubin" ||
    fail 'cuDNN strided pointwise PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_pointwise_strided_value_v1 --parameter-size 160 \
    --ptx "$pointwise_fixture.ptx" --cubin "$pointwise_fixture.sm_86.cubin" ||
    fail 'cuDNN by-value strided pointwise PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_pointwise_predicate_v1 --parameter-size 160 \
    --ptx "$pointwise_fixture.ptx" --cubin "$pointwise_fixture.sm_86.cubin" ||
    fail 'cuDNN packed predicate pointwise PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_pointwise_softmax_v1 --parameter-size 160 \
    --ptx "$pointwise_fixture.ptx" --cubin "$pointwise_fixture.sm_86.cubin" ||
    fail 'cuDNN safe softmax pointwise PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rng_bernoulli_v1 --parameter-size 80 \
    --ptx "$pointwise_fixture.ptx" --cubin "$pointwise_fixture.sm_86.cubin" ||
    fail 'cuDNN Bernoulli RNG PTX/cubin ABI verification failed'
spmv_fixture="$REPO_ROOT/cuda/kernels/cusparse/spmv"
verify_nvptx_fixture "$spmv_fixture.ptx" nvk_cusparse_spmv
verify_sha256 "$spmv_fixture.ptx" 82712766492255a9ad974ef8c3ef6f86de72e2a50dd08f456492166fd2560181
verify_sha256 "$spmv_fixture.sm_86.cubin" 95d369700143d66d436ac73fde4ffd018883c96a16bb08c3cad95846c92f76a1
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusparse_spmv --parameter-size 120 \
    --ptx "$spmv_fixture.ptx" --cubin "$spmv_fixture.sm_86.cubin" ||
    fail 'cuSPARSE SpMV PTX/cubin ABI verification failed'
spmm_fixture="$REPO_ROOT/cuda/kernels/cusparse/spmm"
verify_nvptx_fixture "$spmm_fixture.ptx" nvk_cusparse_spmm
verify_sha256 "$spmm_fixture.ptx" a130fa4d72a3e7ef32c708115b364d1bdecb4eee6231e60a367541ad6d2dcc20
verify_sha256 "$spmm_fixture.sm_86.cubin" 307c7a386bab1c5b1eade5aa796c014d6d1792fb3946b5c09933571b50dd8704
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusparse_spmm --parameter-size 200 \
    --ptx "$spmm_fixture.ptx" --cubin "$spmm_fixture.sm_86.cubin" ||
    fail 'cuSPARSE SpMM PTX/cubin ABI verification failed'
coo_fixtures="$REPO_ROOT/cuda/kernels/cusparse"
verify_sha256 "$coo_fixtures/spmv_coo.ptx" c585bd205948000eea0a1bd071853b59e18aa1d7622cd111e7231105ba5cefdc
verify_sha256 "$coo_fixtures/spmv_coo.sm_86.cubin" ead4233fe420e1f10ff7c3bfe082b3e1412875fcee17721926d456ceb5da958f
verify_sha256 "$coo_fixtures/spmm_coo.ptx" 3d9f3ce6adb87323fce28530a1149372a1507f412629bf496f1df165da03995e
verify_sha256 "$coo_fixtures/spmm_coo.sm_86.cubin" fb758c38df7549d10124acf30f28bcc28997b23fa9437430d18106651ce8a9ac
for fixture in spmv_coo:120 spmm_coo:200; do
    kernel=${fixture%:*}
    parameter_size=${fixture#*:}
    verify_nvptx_fixture "$coo_fixtures/$kernel.ptx" "nvk_cusparse_$kernel"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cusparse_$kernel" --parameter-size "$parameter_size" \
        --ptx "$coo_fixtures/$kernel.ptx" --cubin "$coo_fixtures/$kernel.sm_86.cubin" ||
        fail "cuSPARSE $kernel PTX/cubin ABI verification failed"
done
spsv_fixture="$REPO_ROOT/cuda/kernels/cusparse/spsv"
verify_sha256 "$spsv_fixture.ptx" 7a028a7b8a38b4aeaba9e51b3e8d9875cdce73b7e07ea24c99caaab60bdda138
verify_sha256 "$spsv_fixture.sm_86.cubin" 597d9b246ecc652ecad0e07eb39d2e7f775b8e14cdd74da575830270b318c313
for mode in host device; do
    verify_nvptx_fixture "$spsv_fixture.ptx" "nvk_cusparse_spsv_$mode"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cusparse_spsv_$mode" --parameter-size 96 \
        --ptx "$spsv_fixture.ptx" --cubin "$spsv_fixture.sm_86.cubin" ||
        fail "cuSPARSE SpSV $mode PTX/cubin ABI verification failed"
done
legacy_sparse_fixture="$REPO_ROOT/cuda/kernels/cusparse/legacy"
verify_sha256 "$legacy_sparse_fixture.ptx" 1c69d03de0fd819dfb60bed5bf6c02960ded16e28b4216a0222982e27655d7b8
verify_sha256 "$legacy_sparse_fixture.sm_86.cubin" fe23967bd6519a0be6b91def9fdddacc5af09a696eb630f610a9681ca0bd0d24
for spec in identity_permutation:16 xcoo2csr:32 csrgeam2_count:64 csrgeam2_scan:32 \
    scsrgeam2:152 dcsrgeam2:152 ccsrgeam2:152 zcsrgeam2:152; do
    entry="nvk_cusparse_${spec%%:*}"
    verify_nvptx_fixture "$legacy_sparse_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size "${spec##*:}" \
        --ptx "$legacy_sparse_fixture.ptx" --cubin "$legacy_sparse_fixture.sm_86.cubin" ||
        fail "cuSPARSE legacy PTX/cubin ABI verification failed: $entry"
done

bsrmm_fixture="$REPO_ROOT/cuda/kernels/cusparse/bsrmm_expand.sm_86"
verify_sha256 "$bsrmm_fixture.ptx" 3e0b3241eea13e7862c623ca4bdb1d2752fe1dcc681f38b2ff6fdfa27f3a33c0
verify_sha256 "$bsrmm_fixture.cubin" cea4cf57c47389d91573321871e60ea6086d522bffd73ff42b14b8c62827e9e3
for spec in validate_row_offsets:8,8,4,4,4 expand_row_offsets:8,8,8,4,4,4,4 \
    expand_values_f32:8,8,8,8,8,8,8,4,4,4,4,4,4 \
    expand_values_f64:8,8,8,8,8,8,8,4,4,4,4,4,4; do
    entry="nvk_cusparse_bsrmm_${spec%:*}"
    verify_nvptx_fixture "$bsrmm_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --scalar-widths "${spec#*:}" \
        --ptx "$bsrmm_fixture.ptx" --cubin "$bsrmm_fixture.cubin" ||
        fail "cuSPARSE BSRMM ABI verification failed: $entry"
done

for precision in f32 f64 c32 c64; do
    entry="nvk_cusparse_bsr_product_$precision"
    verify_nvptx_fixture "$bsrmm_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 128 \
        --ptx "$bsrmm_fixture.ptx" --cubin "$bsrmm_fixture.cubin" ||
        fail "cuSPARSE direct BSR product ABI verification failed: $entry"
done

bsrsv2_fixture="$REPO_ROOT/cuda/kernels/cusparse/bsrsv2"
verify_sha256 "$bsrsv2_fixture.ptx" 0e5576e68aa3b6a9d130fce91441c2ba47bffcf60c0735ff3c216ecdce6167b7
verify_sha256 "$bsrsv2_fixture.sm_86.cubin" cac91afbff5a2e847aab9451517064b84a2c1b760636789b175ad21194e062b2
for spec in analysis solve_f32 solve_f64; do
    entry="nvk_cusparse_bsrsv2_$spec"
    verify_nvptx_fixture "$bsrsv2_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 112 \
        --ptx "$bsrsv2_fixture.ptx" --cubin "$bsrsv2_fixture.sm_86.cubin" ||
        fail "cuSPARSE BSRsv2 ABI verification failed: $entry"
done

bsrsv2_complex_fixture="$REPO_ROOT/cuda/kernels/cusparse/bsrsv2_complex"
verify_sha256 "$bsrsv2_complex_fixture.ptx" 0e6fbe2053ee124f96ba7caf21e5b0857df1e25b7527ac96e6a61e609690d445
verify_sha256 "$bsrsv2_complex_fixture.sm_86.cubin" 38399a0c427cec89ba340c91ff309d0fd5b2fecf20d6fe042b22828163572f00
for spec in c32 c64; do
    entry="nvk_cusparse_bsrsv2_solve_$spec"
    verify_nvptx_fixture "$bsrsv2_complex_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 120 \
        --ptx "$bsrsv2_complex_fixture.ptx" \
        --cubin "$bsrsv2_complex_fixture.sm_86.cubin" ||
        fail "cuSPARSE complex BSRsv2 ABI verification failed: $entry"
done

bsrsm2_fixture="$REPO_ROOT/cuda/kernels/cusparse/bsrsm2"
verify_sha256 "$bsrsm2_fixture.ptx" 45f4c72e2189b244b774d6f1259b283b440a4f96a58b8359ab547982cb66371e
verify_sha256 "$bsrsm2_fixture.sm_86.cubin" 0e00fc63f2bbf60c80640e4907d9feda7a865b3a125afd3892e23c243667cc89
for spec in analysis solve_f32 solve_f64 solve_c32 solve_c64; do
    entry="nvk_cusparse_bsrsm2_$spec"
    verify_nvptx_fixture "$bsrsm2_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 136 \
        --ptx "$bsrsm2_fixture.ptx" --cubin "$bsrsm2_fixture.sm_86.cubin" ||
        fail "cuSPARSE BSRSM2 ABI verification failed: $entry"
done

sddmm_fixture="$REPO_ROOT/cuda/kernels/cusparse/sddmm"
verify_sha256 "$sddmm_fixture.ptx" 9bee11716b5bcef9d9311b0dd893b57306811274545288e786b12973fcc6047b
verify_sha256 "$sddmm_fixture.sm_86.cubin" dfdaf983d1722852a058f35b444b7f8b00f072cc4480b790a1530045a9bbe91c
verify_nvptx_fixture "$sddmm_fixture.ptx" nvk_cusparse_sddmm
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusparse_sddmm --parameter-size 176 \
    --ptx "$sddmm_fixture.ptx" --cubin "$sddmm_fixture.sm_86.cubin" ||
    fail 'cuSPARSE SDDMM PTX/cubin ABI verification failed'

sort_fixture="$REPO_ROOT/cuda/kernels/cusparse/legacy_sort"
verify_sha256 "$sort_fixture.ptx" 5da06a383e72f7b4be0164543100b9a32a3012bbdc2158343806571963061fff
verify_sha256 "$sort_fixture.sm_86.cubin" 672c056d1c09380ea85d697e99376f10ce734ec061ed5cb4bd0f0c5a7f4c0367
for entry in nvk_cusparse_coosort_merge_pass nvk_cusparse_csrsort_merge_pass; do
    verify_nvptx_fixture "$sort_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 64 \
        --ptx "$sort_fixture.ptx" --cubin "$sort_fixture.sm_86.cubin" ||
        fail "cuSPARSE sort PTX/cubin ABI verification failed: $entry"
done

spgemm_fixture="$REPO_ROOT/cuda/kernels/cusparse/spgemm"
verify_nvptx_fixture "$spgemm_fixture.ptx" nvk_cusparse_spgemm
verify_sha256 "$spgemm_fixture.ptx" bb42286117c0a9f57c5e9a47d59aaa457ea9cb2dcaea4129812f7259e49270f5
verify_sha256 "$spgemm_fixture.sm_86.cubin" 1982dac03f46013e6f501909e58c8099a3e8cb5f1cd6f1102943b3a59be605dd
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusparse_spgemm --parameter-size 248 \
    --ptx "$spgemm_fixture.ptx" --cubin "$spgemm_fixture.sm_86.cubin" ||
    fail 'cuSPARSE SpGEMM PTX/cubin ABI verification failed'
cusolver_fixture="$REPO_ROOT/cuda/kernels/cusolver/cholesky"
verify_sha256 "$cusolver_fixture.ptx" d5c7fcd8018b9f369da5843fd820e3411c200d8ec84d1fec5d165a0ddb71b8c3
verify_sha256 "$cusolver_fixture.sm_86.cubin" ed8153694f095105b8ca23a70bf4f2d762b12f5fb0770a9f45c18dc13ae0ffc4
for precision in s d; do
    verify_nvptx_fixture "$cusolver_fixture.ptx" "nvk_cusolver_${precision}potrf" 8
    verify_nvptx_fixture "$cusolver_fixture.ptx" "nvk_cusolver_${precision}potrs" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cusolver_${precision}potrf" --parameter-size 32 \
        --ptx "$cusolver_fixture.ptx" --cubin "$cusolver_fixture.sm_86.cubin" ||
        fail "cuSOLVER ${precision}potrf PTX/cubin ABI verification failed"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cusolver_${precision}potrs" --parameter-size 48 \
        --ptx "$cusolver_fixture.ptx" --cubin "$cusolver_fixture.sm_86.cubin" ||
        fail "cuSOLVER ${precision}potrs PTX/cubin ABI verification failed"
done
for spec in spotrf:32 dpotrf:32 spotrs:48 dpotrs:48; do
    entry="nvk_cusolver_${spec%%:*}_batched"
    verify_nvptx_fixture "$cusolver_fixture.ptx" "$entry" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size "${spec##*:}" \
        --ptx "$cusolver_fixture.ptx" --cubin "$cusolver_fixture.sm_86.cubin" ||
        fail "cuSOLVER batched Cholesky PTX/cubin ABI verification failed: $entry"
done
complex_cholesky_fixture="$REPO_ROOT/cuda/kernels/cusolver/complex_cholesky"
verify_sha256 "$complex_cholesky_fixture.ptx" 5e509a57de2115fc94c0cd2788c4ae99ab3ecf99017c2b98d7f7ed9ff48eb358
verify_sha256 "$complex_cholesky_fixture.sm_86.cubin" f1db23c2f156fa2031b2df8f0886338680840fec9f7b1269db16e33856e3d78b
for precision in c z; do
    for spec in potrf:32 potrs:48 potrf_batched:32 potrs_batched:48; do
        entry="nvk_cusolver_${precision}${spec%%:*}"
        verify_nvptx_fixture "$complex_cholesky_fixture.ptx" "$entry" 8
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size "${spec##*:}" \
            --ptx "$complex_cholesky_fixture.ptx" --cubin "$complex_cholesky_fixture.sm_86.cubin" ||
            fail "cuSOLVER complex Cholesky PTX/cubin ABI verification failed: $entry"
    done
done
lu_fixture="$REPO_ROOT/cuda/kernels/cusolver/lu"
verify_sha256 "$lu_fixture.ptx" 81e20c4396d571f74433f9574596a6967e445bdaaa64a38d01b521bebd6fca77
verify_sha256 "$lu_fixture.sm_86.cubin" 93cacacc21739a12e07a98bad1e4e5b938355ed9c6a51d3550b9be36fe7be46f
for precision in s d c z; do
    verify_nvptx_fixture "$lu_fixture.ptx" "nvk_cusolver_${precision}getrf" 8
    verify_nvptx_fixture "$lu_fixture.ptx" "nvk_cusolver_${precision}getrs" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cusolver_${precision}getrf" --parameter-size 40 \
        --ptx "$lu_fixture.ptx" --cubin "$lu_fixture.sm_86.cubin" ||
        fail "cuSOLVER ${precision}getrf PTX/cubin ABI verification failed"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cusolver_${precision}getrs" --parameter-size 56 \
        --ptx "$lu_fixture.ptx" --cubin "$lu_fixture.sm_86.cubin" ||
        fail "cuSOLVER ${precision}getrs PTX/cubin ABI verification failed"
done
geqrf_fixture="$REPO_ROOT/cuda/kernels/cusolver/geqrf"
verify_sha256 "$geqrf_fixture.ptx" 47d087f972c9895a307a169f9c2607831941c20b98c415c160d4835bc0fb43b6
verify_sha256 "$geqrf_fixture.sm_86.cubin" b02b6fa2a8d566018661a553b2fbcb78e90a2c520f793c7387f09a5a154b2d20
for precision in s d; do
    verify_nvptx_fixture "$geqrf_fixture.ptx" "nvk_cusolver_${precision}geqrf" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cusolver_${precision}geqrf" --parameter-size 40 \
        --ptx "$geqrf_fixture.ptx" --cubin "$geqrf_fixture.sm_86.cubin" ||
        fail "cuSOLVER ${precision}geqrf PTX/cubin ABI verification failed"
done
potri_fixture="$REPO_ROOT/cuda/kernels/cusolver/potri"
verify_sha256 "$potri_fixture.ptx" e81f06889b72350086def77c9a20b692bc43b3caa218f4255b6b62a6c9e72365
verify_sha256 "$potri_fixture.sm_86.cubin" 1c909446fe05d8651c9a3c5ef5651a03b0746743efd9e638e17d93122398dbe8
for precision in s d; do
    kernel="nvk_cusolver_${precision}potri"
    verify_nvptx_fixture "$potri_fixture.ptx" "$kernel" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$kernel" --parameter-size 40 \
        --ptx "$potri_fixture.ptx" --cubin "$potri_fixture.sm_86.cubin" ||
        fail "cuSOLVER $kernel PTX/cubin ABI verification failed"
done
complex_unmqr_fixture="$REPO_ROOT/cuda/kernels/cusolver/complex_unmqr"
verify_sha256 "$complex_unmqr_fixture.ptx" f84c4225dcf70b083e243178e8672156d5f7440b024a8014ed5698f8a3ad7eb3
verify_sha256 "$complex_unmqr_fixture.sm_86.cubin" 0efb530814300b4918771f61b4a220e09af7523b22f28538a46b3b5fe87c959d
for entry in nvk_cusolver_cunmqr nvk_cusolver_zunmqr; do
    verify_nvptx_fixture "$complex_unmqr_fixture.ptx" "$entry" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 64 \
        --ptx "$complex_unmqr_fixture.ptx" --cubin "$complex_unmqr_fixture.sm_86.cubin" ||
        fail "cuSOLVER complex UNMQR ABI verification failed: $entry"
done

complex_qr_fixture="$REPO_ROOT/cuda/kernels/cusolver/complex_geqrf"
verify_sha256 "$complex_qr_fixture.ptx" c0d8a61be52141e75edd3813540e5a7899c90f0b5afc16a18ca8d2a6ecfa0ddd
verify_sha256 "$complex_qr_fixture.sm_86.cubin" 69673bfffd71daa42dd226944eaf407e68576141838b7587e4a6dfa8b8994ad9
for precision in c z; do
    entry="nvk_cusolver_${precision}geqrf"
    verify_nvptx_fixture "$complex_qr_fixture.ptx" "$entry" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 40 \
        --ptx "$complex_qr_fixture.ptx" --cubin "$complex_qr_fixture.sm_86.cubin" ||
        fail "cuSOLVER complex QR PTX/cubin ABI verification failed: $entry"
done
ungqr_fixture="$REPO_ROOT/cuda/kernels/cusolver/complex_ungqr"
verify_sha256 "$ungqr_fixture.ptx" 92517a0e7e6c291a3ae9f9f49150cc494fd90eb3087e01e6c5d75039c80b5178
verify_sha256 "$ungqr_fixture.sm_86.cubin" 424526b1d4db669a8241b7194f3ed05f420b105e59b77a77472d4352120032fe
for precision in c z; do
    for spec in ungqr_copy:32 ungqr:48; do
        entry="nvk_cusolver_${precision}${spec%:*}"
        verify_nvptx_fixture "$ungqr_fixture.ptx" "$entry" 8
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size "${spec#*:}" \
            --ptx "$ungqr_fixture.ptx" --cubin "$ungqr_fixture.sm_86.cubin" ||
            fail "cuSOLVER complex UNGQR ABI verification failed: $entry"
    done
done

orgqr_fixture="$REPO_ROOT/cuda/kernels/cusolver/orgqr"
verify_sha256 "$orgqr_fixture.ptx" 9de16ae400717442b31b422ce179405796f907a969cba1e6d7ed0a122796a4d7
verify_sha256 "$orgqr_fixture.sm_86.cubin" 0ade5da2932296749af8b58d852664004b4fec11effd5a82989a784278fc929f
for precision in s d; do
    for fixture in orgqr_copy:32 orgqr:48; do
        kernel="nvk_cusolver_${precision}${fixture%:*}"
        verify_nvptx_fixture "$orgqr_fixture.ptx" "$kernel" 8
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$kernel" --parameter-size "${fixture#*:}" \
            --ptx "$orgqr_fixture.ptx" --cubin "$orgqr_fixture.sm_86.cubin" ||
            fail "cuSOLVER $kernel PTX/cubin ABI verification failed"
    done
done
ormqr_fixture="$REPO_ROOT/cuda/kernels/cusolver/ormqr"
verify_sha256 "$ormqr_fixture.ptx" d7a85fee7f931eccdc957fb765ee6137bfe4d7f8ca2ace5c00579b40ac985f74
verify_sha256 "$ormqr_fixture.sm_86.cubin" 407d5786a7ec63ab1601948216c1b67b5648221696ef7c9daf3acb3fee1066ab
for precision in s d; do
    kernel="nvk_cusolver_${precision}ormqr"
    verify_nvptx_fixture "$ormqr_fixture.ptx" "$kernel" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$kernel" --parameter-size 64 \
        --ptx "$ormqr_fixture.ptx" --cubin "$ormqr_fixture.sm_86.cubin" ||
        fail "cuSOLVER $kernel PTX/cubin ABI verification failed"
done
curand_fixture="$REPO_ROOT/cuda/kernels/curand/curand_philox"
verify_nvptx_fixture "$curand_fixture.ptx" nvk_curand_philox_generate
verify_sha256 "$curand_fixture.ptx" 8c82ea7ae9842f5d3708de86f83937d6d2b03b7432ad0592eeb44d16eaa97abc
verify_sha256 "$curand_fixture.sm_86.cubin" 5892279caaeca9fb8957f258a1a41403a3317e9bd8971f8a9b2719379fa1bbbb
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_curand_philox_generate --parameter-size 48 \
    --ptx "$curand_fixture.ptx" --cubin "$curand_fixture.sm_86.cubin" ||
    fail 'cuRAND Philox PTX/cubin ABI verification failed'

fft_fixture="$REPO_ROOT/cuda/kernels/cufft/fft_kernels"
for kernel in nvk_cufft_radix2_stage nvk_cufft_radix2_stage_z \
    nvk_cufft_transpose nvk_cufft_transpose_z nvk_cufft_permute3d \
    nvk_cufft_permute3d_z nvk_cufft_expand_hermitian3d \
    nvk_cufft_expand_hermitian3d_z; do
    verify_nvptx_fixture "$fft_fixture.ptx" "$kernel"
done
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cufft_permute3d \
    --scalar-widths 8,8,4,4,4,4,4,4,4 \
    --ptx "$fft_fixture.ptx" --cubin "$fft_fixture.sm_86.cubin" ||
    fail 'cuFFT rank-3 permutation PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cufft_permute3d_z \
    --scalar-widths 8,8,4,4,4,4,4,4,4 \
    --ptx "$fft_fixture.ptx" --cubin "$fft_fixture.sm_86.cubin" ||
    fail 'cuFFT rank-3 FP64 permutation PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cufft_expand_hermitian3d \
    --scalar-widths 8,8,4,4,4,4 \
    --ptx "$fft_fixture.ptx" --cubin "$fft_fixture.sm_86.cubin" ||
    fail 'cuFFT rank-3 Hermitian expansion PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cufft_expand_hermitian3d_z \
    --scalar-widths 8,8,4,4,4,4 \
    --ptx "$fft_fixture.ptx" --cubin "$fft_fixture.sm_86.cubin" ||
    fail 'cuFFT rank-3 FP64 Hermitian expansion PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cufft_copy_embedded --parameter-size 72 \
    --ptx "$fft_fixture.ptx" --cubin "$fft_fixture.sm_86.cubin" ||
    fail 'cuFFT embedded transfer PTX/cubin ABI verification failed'
verify_sha256 "$fft_fixture.cu" 873ea174beaa8cc1d24522b3ddcf48b4e610f334b541dfefe305e2d80e7814c6
verify_sha256 "$fft_fixture.ptx" 3137fbc1923ab9078917e06f5821afc9cd85e33cf269fb3f18697599306b0669
verify_sha256 "$fft_fixture.sm_86.cubin" a510bb0655568048877976585bfe25dc69747e3f79826e8527a3548cb93937cd
op_tensor_fixture="$REPO_ROOT/cuda/kernels/cudnn/op_tensor_f32"
verify_nvptx_fixture "$op_tensor_fixture.ptx" nvk_cudnn_op_tensor_f32
verify_sha256 "$op_tensor_fixture.ptx" 9a8128187ed6c1dd7d170ba598f2db2c7875749cf8f5876aecbac3e37e76e567
verify_sha256 "$op_tensor_fixture.sm_86.cubin" 58a9aeed819a4b81b49ad87d45df709e0bfc746c2d2eda444ffb5372ca10f0a3
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_op_tensor_f32 --parameter-size 136 \
    --ptx "$op_tensor_fixture.ptx" --cubin "$op_tensor_fixture.sm_86.cubin" ||
    fail 'cuDNN OpTensor PTX/cubin ABI verification failed'
verify_nvptx_fixture "$op_tensor_fixture.ptx" nvk_cudnn_tensor_update_f32
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_tensor_update_f32 --parameter-size 96 \
    --ptx "$op_tensor_fixture.ptx" --cubin "$op_tensor_fixture.sm_86.cubin" ||
    fail 'cuDNN tensor update PTX/cubin ABI verification failed'
verify_nvptx_fixture "$op_tensor_fixture.ptx" nvk_cudnn_tensor_fill_f32
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_tensor_fill_f32 --parameter-size 64 \
    --ptx "$op_tensor_fixture.ptx" --cubin "$op_tensor_fixture.sm_86.cubin" ||
    fail 'cuDNN tensor fill PTX/cubin ABI verification failed'

if [[ -n $RENDERER_ARCHIVE ]]; then
    include_renderer
elif [[ -n $RENDERER_BUILD_DIR ]]; then
    include_self_built_renderer
fi

cat > "$package_root/VERSION" <<EOF
package=NVK CUDA compatibility SDK
source_commit=$git_commit
sdk_inputs=$tree_state
architecture=x86_64
target_gpu=RTX 3080 sm_86
cusparse_abi=12.5.10.65
cusolver_abi=11.7.5.82
EOF
if [[ -n $RENDERER_ARCHIVE ]]; then
    cat >> "$package_root/VERSION" <<EOF
renderer=NullMoth-NVK-3.1
renderer_sha256=$RENDERER_MEMBER_SHA256
renderer_default=SDK-bundled
EOF
elif [[ -n $RENDERER_BUILD_DIR ]]; then
    cat >> "$package_root/VERSION" <<EOF
renderer=self-built-NVK
renderer_source_project=$self_renderer_source_project
renderer_source_revision=$self_renderer_source_revision
renderer_sha256=$self_renderer_sha256
renderer_default=SDK-bundled
EOF
else
    cat >> "$package_root/VERSION" <<'EOF'
renderer=system
renderer_default=system-path
EOF
fi

cat > "$package_root/README.txt" <<'EOF'
NVK CUDA Compatibility SDK for Intel macOS

This experimental SDK provides limited CUDA Driver and Runtime APIs, cuBLAS,
descriptor-based cuBLASLt matrix multiplication, cuSPARSE real CSR/CSC/COO
SpMV and strided-batch SpMM, cuSOLVER Cholesky, LU, QR and real or complex
symmetric and Hermitian eigenpairs,
cuFFT FP32 and FP64 1D transforms, cuRAND Philox, a limited
NVRTC-compatible compiler API, and cuDNN-compatible convolution, pooling,
softmax and operation graphs. A limited nvJitLink API
adapter supports PTX linking and device-LTO linking through an isolated worker.
CUDA Graph supports selected kernel and memory nodes, event wait and record
nodes, event-linked stream capture, executable update and replay. Its event
record nodes update CUDA events using GPU timestamps when timing is enabled.
The CUDA 12.9 per-thread default-stream ABI covers the implemented copies,
fills, stream queries and launch paths on the SDK's CUDA owner thread.
It is for native x86_64 macOS host programs that load compatible NVIDIA sm_86 cubins. Its GPU
backend is a native NVIDIA NVK Vulkan ICD. An SDK-local renderer may be a
self-built NVK build or the separately identified official NullMoth v3.1
binary. It is not an NVIDIA CUDA Toolkit and does not include NVCC, NVIDIA
CUDA driver libraries, or a model. The NVRTC adapter loads matching NVIDIA
12.9.86 Linux x86_64 NVRTC libraries from a user cache; it does not bundle
those vendor binaries. The nvJitLink adapter likewise uses the matched
external NVIDIA 12.9.86 linker from a verified user cache.

Requirements

- Intel x86_64 macOS.
- An installed NVK driver with a compatible NVIDIA GPU and
  VK_NVX_binary_import. RTX 3080 / GA102 sm_86 is the tested configuration.
- Xcode Command Line Tools to compile native macOS host programs.

Use the test programs

From this extracted directory, run:

  ./bin/vector_add ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/function_resources ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/matmul ./cuda/kernels/macuda/gemm.sm_86.cubin
  ./bin/runtime_vector_add ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/runtime_launch_config ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/legacy_argument_sizes
  NVK_CUDA_GEMM_CUBIN=./cuda/kernels/macuda/gemm.sm_86.cubin ./bin/runtime_matmul
  NVK_CUDA_GEMM_CUBIN=./cuda/kernels/macuda/gemm.sm_86.cubin ./bin/gemm_ex
  NVK_CUDA_GEMM_CUBIN=./cuda/kernels/macuda/gemm.sm_86.cubin \
    NVK_CUBLAS_GEMM_BATCHED_EX_CUBIN=./cuda/kernels/cublaslt/gemm_batched_ptrarray.sm_86.cubin \
    ./bin/cublas_gemm_batched_ex
  NVK_CUDA_GEMM_CUBIN=./cuda/kernels/macuda/gemm.sm_86.cubin \
    NVK_CUBLAS_STRSM_BATCHED_CUBIN=./cuda/kernels/cublas/strsm_batched.sm_86.cubin \
    ./bin/cublas_strsm_batched
  NVK_CUDA_GEMM_CUBIN=./cuda/kernels/macuda/gemm.sm_86.cubin \
    NVK_CUBLAS_GEQRF_BATCHED_CUBIN=./cuda/kernels/cublas/geqrf_batched.sm_86.cubin \
    ./bin/cublas_geqrf_batched_gpu
  NVK_CUBLAS_GELS_BATCHED_CUBIN=./cuda/kernels/cublas/gels_batched.sm_86.cubin \
    ./bin/cublas_gels_batched_gpu
  ./bin/cublaslt_matmul
  ./bin/pitched_alloc
  ./bin/pitched_copy
  ./bin/pitched_copy3d
  ./bin/pitched_copy3d_ptds
  ./bin/pitched_memset
  ./bin/pitched_memset_ptds
  ./bin/driver_memset_16_32
  ./bin/driver_memset_16_32_ptds
  ./bin/cuda_graph_memset_nodes
  ./bin/device_pci
  ./bin/device_attributes
  ./bin/device_flags
  ./bin/device_va_guard
  ./bin/device_max_allocation_size
  ./bin/device_reset ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/runtime_capabilities
  ./bin/driver_proc_address ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/driver_library ./cuda/kernels/vector_add.sm_86.cubin --lazy
  ./bin/driver_module_introspection ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/stream_metadata_identity_gpu
  ./bin/stream_metadata_identity_gpu_ptds
  ./bin/driver_library ./cuda/kernels/vector_add.sm_86.cubin --eager --file
  ./bin/runtime_library ./cuda/kernels/vector_add.sm_86.cubin --set-attribute
  ./bin/driver_copy3d
  ./bin/driver_copy3d_ptds
  ./bin/driver_copy2d
  ./bin/driver_copy2d_ptds
  ./bin/driver_vmm ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/runtime_graph_dependencies ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/cache-nvrtc
  ./bin/cache-nvrtc --verify
  ./bin/cache-nvjitlink --verify
  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 ./bin/cuda_jit_flags_gpu ./cuda/kernels/vector_add.ptx
  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 ./bin/cuda_jit_flags_gpu ./cuda/kernels/vector_add.ptx --runtime-file
  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 ./bin/driver_link_max_registers_gpu
  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 ./bin/nvrtc_compile_run
  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 ./bin/nvrtc_compile_run --flow-callback
  ./bin/nvrtc_extended_abi
  ./bin/nvrtc_extended_abi --compile-optix
  ./bin/nvrtc_pch_artifact
  ./bin/nvrtc_flow_callback
  ./bin/nvrtc_type_name
  ./bin/occupancy
  ./bin/default_stream_handles
  ./bin/blas_handle
  ./bin/ggml_scale_driver ./tests/llama-scale/scale.sm_86.cubin
  NVK_CUDNN_CUBIN=./cuda/kernels/cudnn/conv2d_f32.sm_86.cubin ./bin/cudnn_forward
  NVK_CUDNN_SOFTMAX_CUBIN=./cuda/kernels/cudnn/softmax_f32.sm_86.cubin ./bin/cudnn_softmax
  NVK_CUDNN_ACTIVATION_CUBIN=./cuda/kernels/cudnn/activation_f32.sm_86.cubin \
    ./bin/cudnn_activation
  NVK_CUDNN_POOLING_CUBIN=./cuda/kernels/cudnn/pooling_f32.sm_86.cubin \
    NVK_CUDNN_RESAMPLE_CUBIN=./cuda/kernels/cudnn/resample_f32.sm_86.cubin \
    ./bin/cudnn_pooling
  ./bin/cudnn_batchnorm
  NVK_CUDNN_NORM_FORWARD_CUBIN=./cuda/kernels/cudnn/norm_forward.sm_86.cubin \
    ./bin/cudnn_norm
  NVK_CUDNN_CUBIN=./cuda/kernels/cudnn/conv2d_f32.sm_86.cubin \
    NVK_CUDNN_NORM_BACKWARD_CUBIN=./cuda/kernels/cudnn/norm_backward.sm_86.cubin \
    ./bin/cudnn_norm_backward
  ./bin/cudnn_sdpa
  NVK_CUDNN_CUBIN=./cuda/kernels/cudnn/conv2d_f32.sm_86.cubin \
    NVK_CUDNN_BACKWARD_CUBIN=./cuda/kernels/cudnn/conv2d_backward_f32.sm_86.cubin \
    ./bin/cudnn_backward
  ./bin/cudnn_graph
  ./bin/clang_host_vector_add
  ./bin/stream_events
  ./bin/cuda_graph ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/stream_capture_dependencies_cpu
  ./bin/stream_capture_to_graph_cpu
  ./bin/stream_capture_to_graph_rtx ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/stream_capture_dependencies_resolver
  ./bin/cuda_graph_clone ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/cuda_graph_child ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/cuda_graph_mutation
  ./bin/cuda_graph_node_set_params
  ./bin/cuda_graph_exec_kernel_params ./cuda/kernels/vector_add.sm_86.cubin \
    ./cuda/kernels/legacy_argument_sizes.sm_86.cubin
  ./bin/cuda_graph_kernel_node_params_gpu ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/cuda_graph_kernel_node_params_runtime_gpu ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/cuda_graph_exec_event_setters
  ./bin/cuda_graph_node_enabled ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/cuda_profiler_control
  ./bin/cuda_device_discovery_threads
  ./bin/cuda_host_function ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/cuda_multihost_graph
  sh ./tests/run_init_coordinator_host.sh
  ./bin/graph_dot ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/library_streams
  ./bin/async_memory
  ./bin/memory_pools
  ./bin/graph_memory
  ./bin/fft
  ./bin/cusparse_spmv
  ./bin/cusparse_spmm
  ./bin/cusparse_coo
  ./bin/cusparse_spsv
  ./bin/cusparse_legacy_gpu
  ./bin/cusparse_csrgeam2_gpu
  ./bin/cusparse_bsrmm_gpu
  ./bin/cusparse_bsrsv2_gpu
  ./bin/cusparse_bsrsv2_complex_gpu
  ./bin/cusparse_bsrsm2_gpu
  python3 ./tests/cusparse_bsrsm2_oracle.py
  ./bin/cusparse_bsrsv2_oracle_test
  python3 ./tests/cusparse_bsrsv2_complex_oracle.py
  ./bin/cusparse_legacy_sort_gpu
  ./bin/cusparse_legacy_csr_sort_gpu
  ./bin/cusparse_spsm_gpu
  ./bin/cusparse_sddmm_gpu
  ./bin/cusparse_spgemm
  ./bin/cusolver_cholesky
  ./bin/cusolver_cholesky_batched_gpu
  ./bin/cusolver_complex_cholesky_gpu
  ./bin/cusolver_potri
  ./bin/cusolver_lu
  ./bin/cusolver_complex_lu_gpu
  ./bin/cusolver_qr
  ./bin/cusolver_xgeqrf_generic_gpu
  ./bin/cusolver_complex_geqrf_gpu
  ./bin/cusolver_complex_ungqr_gpu
  ./bin/cusolver_complex_unmqr_gpu
  ./bin/cusolver_complex_gesvd_gpu
  ./bin/cusolver_sytrs_gpu
  ./bin/cusolver_gesvdj_gpu
  ./bin/cusolver_orgqr
  ./bin/cusolver_ormqr
  ./bin/curand_philox
  ./bin/cublas_vectors
  ./bin/cublas_vectors_double
  ./bin/cublas_reductions
  ./bin/cublas_reductions_double
  ./bin/cublas_complex_dot_gpu
  ./bin/cublas_complex_gemv_gpu
  ./bin/cublas_gemv_strided_batched_gpu
  ./bin/cublas_trsm_typed_gpu
  ./bin/cublas_lu_batched_gpu
  ./bin/cublas_dgemm_double_gpu
  ./bin/cublas_complex_gemm_gpu
  ./bin/fft_double
  ./bin/fft_plan_many
  ./bin/fft_xt_workarea
  ./bin/cufft_library_metadata
  ./bin/cufft_plan_many64_abi
  ./bin/cufft_plan_many64_gpu
  ./bin/cufft_rank3_cpu
  ./bin/cufft_plan3d_abi
  ./bin/cufft_plan3d_c2c_gpu
  ./bin/cufft_plan3d_z2z_gpu
  ./bin/cufft_plan3d_real_gpu
  ./bin/cufft_rank3_real_cpu
  ./bin/cufft_plan3d_real64_gpu
  ./bin/cufft_plan3d_padded_gpu
  ./bin/cufft_embedded_complex_gpu
  ./bin/cufft_rank3_real64_cpu
  ./bin/cufft_estimate_cpu
  ./bin/cuda_kernel_trace_gpu ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/cupti_runtime_driver_join_gpu ./cuda/kernels/vector_add.sm_86.cubin
  ./bin/cudnn_op_tensor
  ./bin/cudnn_tensor_utilities
  ./bin/cudnn_metadata
  ./bin/cudnn_rnn_descriptor
  ./bin/cudnn_rnn_lstm_f32_cuda
  ./bin/cudnn_rnn_lstm_training_f32_cuda
  ./bin/cudnn_reorder_filter_gpu
  ./bin/cudnn_graph_cuda
  ./bin/cudnn_spatial_transformer_gpu
  ./bin/cudnn_runtime_error
  ./bin/cudnn_gnn_agg_simple_cuda
  ./bin/cudnn_gnn_mha_gat_cuda
  ./bin/cudnn_gnn_mha_gat_backward_cuda
  ./bin/cudnn_gnn_mha_gat_v2_cuda
  ./bin/cudnn_gnn_mha_gat_v2_backward_cuda
  ./bin/cudnn_attn_f32_gpu_regression
  ./bin/cudnn_mha_training_f32_gpu_regression
  ./bin/cudnn_mha_training_projected_f32_gpu_regression
  ./bin/cudnn_b2b_causal_conv1d_gpu
  ./bin/cudnn_fft_causal_conv1d_gpu
  ./bin/cudnn_fft_causal_conv1d_backward_gpu
  ./bin/cudnn_longfft_causal_conv1d_size_query
  ./bin/cudnn_longfft_causal_conv1d_gpu
  ./bin/cudnn_legacy_fusedops_bn_finalize_gpu
  ./bin/cudnn_rnn_tanh_f32_cuda
  ./bin/cudnn_rnn_tanh_training_f32_cuda
  ./bin/cudnn_gnn_agg_maxmin_cuda
  ./bin/cudnn_ctc_gpu_regression
  ./bin/cudnn_causal_conv1d_gpu_regression
  ./bin/cudnn_causal_conv1d_nwh_gpu_regression
  ./bin/cudnn_seq_data
  ./bin/cudnn_error_callback
  ./bin/cudnn_transform_tensor
  ./bin/cudnn_transform_tensor_ex
  ./bin/cudnn_derive_filter_regression
  ./bin/cudnn_folded_conv_backward_data_probe
  ./bin/cudnn_conv2d_backward_fft_gpu
  ./bin/cudnn_im2col
  ./bin/cudnn_normalization
  ./bin/cudnn_lrn_reference
  ./bin/cudnn_divnorm_cpu_oracle
  ./bin/cudnn_divnorm_gpu > cudnn_divnorm_gpu.log
  python3 ./tests/check-cudnn-divnorm-gpu.py < cudnn_divnorm_gpu.log
  ./bin/cudnn_reduce
  ./bin/cudnn_reduce_half_float
  ./bin/cudnn_dropout
  ./bin/cudnn_batchnorm_ex
  ./bin/cudnn_batchnorm_training_mixed_gpu
  ./bin/cudnn_batchnorm_inference_mixed_gpu
  ./bin/cudnn_convolution_bias_activation
  ./bin/host_register ./cuda/kernels/vector_add.sm_86.cubin

Each executable has an @loader_path runpath to the libraries in ./bin.
The cuBLAS, cuDNN, cuFFT, cuSPARSE and cuSOLVER libraries find their default
fixtures relative to the installed libraries. NVK_CUFFT_CUBIN,
NVK_CUSPARSE_SPMV_CUBIN, NVK_CUSPARSE_SPMM_CUBIN, NVK_CUSOLVER_CUBIN,
NVK_CUSOLVER_LU_CUBIN and NVK_CUSOLVER_COMPLEX_GESVD_CUBIN override their
respective image paths. Set NVK_CUSOLVER_CUBIN, NVK_CUSOLVER_LU_CUBIN and
NVK_CUSOLVER_COMPLEX_GESVD_CUBIN explicitly when running SDK workspace tests.
The driver library opens the NVK ICD directly. Selection priority is an
explicit ICD path passed to context creation, CUDA_VK_ICD_LIBRARY, the SDK's
../renderer/libvulkan_nouveau.dylib when bundled, then
/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib. Set CUDA_VK_ICD_LIBRARY to
an absolute dylib path to select a renderer for that process. VK_DRIVER_FILES
does not select this direct library lookup.
Support for linked device calls using relocation type 58 depends on the exact
native NVK renderer selected; the CUDA compatibility SDK does not implement
that relocation itself.

The Clang host-launch sample embeds the checked-in NVIDIA-generated fatbin and
submits its kernel through the Runtime API. cuda/kernels/vector_add.clang.ptx
is a separate PTX image generated from vector_add.cu for inspection; the sample
uses the prebuilt cubin embedded in the fatbin. The package includes build
scripts and sources, but no LLVM toolchain or NVIDIA .so files.

Build one CUDA source into an executable

The optional script compiles the supplied .cu device source with Clang/LLVM,
links its sm_86 PTX using nvJitLink, wraps the cubin with NVIDIA nvFatbin, and
builds a macOS host executable. It needs an LLVM build with NVPTX support plus
compatible Linux x86_64 libnvJitLink.so.12 and libnvfatbin.so.12 files supplied
by you. The SDK does not download or bundle those tools or libraries.

  OUTPUT_DIR=$(mktemp -d)
  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 \
  NVK_CUDA_NVFATBIN=/path/to/libnvfatbin.so.12 \
  CLANG=/path/to/llvm/bin/clang LLC=/path/to/llvm/bin/llc \
  HOST_CLANG=clang++ \
    ./cuda/kernels/build-cu-app.sh \
    ./tests/clang_host_stub.cu "$OUTPUT_DIR/vector_add"

To create a fatbin directly from an existing cubin, provide NVIDIA's
libnvfatbin.so.12 to the small helper. The shared library remains external:

  ./bin/make_nvfatbin /path/to/libnvfatbin.so.12 \
    ./cuda/kernels/vector_add.sm_86.cubin \
    "$OUTPUT_DIR/vector_add.sm_86.nvfatbin" vector_add

For Driver and Runtime fatbin validation, generate plain, raw-LZ4 and
Zstandard samples with make_module_fatbin. Set NVK_CUDA_NVJITLINK for the
PTX-only sample. The GPU test checks guarded results for each loading path.

  FIXTURES=$(mktemp -d)
  ./bin/make_module_fatbin /path/to/libnvfatbin.so.12 \
    ./cuda/kernels/vector_add.ptx ./cuda/kernels/vector_add.sm_86.cubin "$FIXTURES"
  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 \
    ./bin/module_fatbin_gpu all "$FIXTURES/ptx-only-size.fatbin"

Link a native host application

Use these headers with the matching libraries in ./bin. Keep the SDK at its
final location before compiling, then embed that location as an rpath. For
example:

  clang++ -I/path/to/sdk/include app.cpp \
    -L/path/to/sdk/bin -lcudart -lcublasLt -lcublas -lcuda \
    -Wl,-rpath,/path/to/sdk/bin -o app

The implementation supports one owner thread. Explicit streams queue kernels
on one NVK compute queue and support event-based ordering and completion.
Pinned host transfers, device copies and fills can be submitted on streams.
Use an event or synchronize before accessing their results. Ordinary pageable
host downloads complete before the call returns. cudaHostRegister page-locks
ordinary host memory with the OS for Portable and ReadOnly use. HtoD uploads
copy into backend staging before returning, while DtoH downloads complete
before returning. External host-range mapping, Mapped and IoMemory registration
are not supported. cudaHostGetDevicePointer
returns a device address only for the SDK's own Vulkan-backed cudaHostAlloc
buffers; it does not fabricate an alias for externally registered pointers.
The cuFFT subset executes
batched, contiguous FP32 and FP64 1D transforms on the GPU, including in-place real
transforms with cuFFT padding. The cuBLAS subset provides FP32, FP16, and
BF16 GEMM, including strided batches and `cublasGemmBatchedEx` device-pointer
arrays. The pointer-array path supports FP32/FP16/BF16 inputs with FP32
accumulation, FP32 output, host alpha/beta, and the default algorithm;
`cublasSgemmBatched` shares its FP32 implementation. The caller supplies valid
device-resident A/B/C arrays and non-overlapping C outputs. See
`tests/cublas_gemm_batched_ex.c` and `cuda/kernels/cublaslt/README.md`.
The cuBLAS subset also provides FP32 `cublasStrsmBatched` for left/right,
upper/lower, N/T/C and unit/non-unit triangular solves. Its A/B pointer arrays
remain device-resident and are consumed in the selected stream. See
`tests/cublas_strsm_batched.c` and `cuda/kernels/cublas/README.md`.
The cuDNN subset
provides FP32/FP16/BF16 2D and 3D convolution forward, backward-data and
backward-filter with FP32 accumulation, positive-stride data tensors and
packed OIHW/OHWI or OIDHW/ODHWI filters. Legacy v7 queries select the
implemented FMA algorithms. Find and FindEx measure them with GPU events, and
FindEx overwrites the caller's destination tensor. Backward-bias performs FP32 reductions from
FP32/FP16/BF16 input. It also provides FP32 softmax forward/backward for INSTANCE and
CHANNEL modes, FP32/FP16/BF16 2D and 3D pooling forward/backward and FP32 rank-4 batch normalization inference and training with input and parameter gradients. The Backend API executes FP32/FP16/BF16 convolution, supports FP32 destinations
from narrow convolution inputs, and provides mixed-storage pointwise operations,
INT32 index generation and comparisons with packed predicates, binary selection,
FP32 matrix multiplication, FP32/FP16/BF16 2D and 3D Resample pooling and batch normalization inference and training graphs. See tests/cudnn_graph.c for
examples of batch broadcasting, pitched matrices and virtual intermediates.
The kernel rebuild script verifies the sm_86 legacy pooling and Backend
Resample PTX/cubin fixtures. From the SDK root, supply LLVM, NVIDIA's Linux
nvJitLink library and the SDK's bundled `ptxjit` helper.

  CLANG=/path/to/llvm/bin/clang LLC=/path/to/llvm/bin/llc \
  PTXJIT="$PWD/bin/ptxjit" NVJITLINK=/path/to/libnvJitLink.so.12 \
    ./cuda/kernels/cudnn/rebuild-pooling-f32.sh

Pass `resample` to the same command to build the FP32, FP16 and BF16 Resample entries. The script
checks the 168-byte legacy pooling, 200-byte 2D Resample and 240-byte 3D Resample parameter blocks, ELF64 CUDA
ABI and sm_86 target, device symbols, and the pinned PTX/cubin hashes.
The Runtime `cudaLaunchKernelExC` path accepts no launch attributes or
`cudaLaunchAttributeIgnore`; other known attributes return not-supported, and
unknown IDs/configuration errors are rejected. Function attributes are read
from cubin metadata and can be unavailable when the image does not establish
all requested values; Runtime `cudaFuncGetAttributes` may fail as a whole when
a required field is missing. When the image lacks recorded ptxas options, the
Driver cache-mode query returns CUDA_ERROR_NOT_SUPPORTED and the Runtime
cacheModeCA field uses the SDK default of 0.

The cuBLASLt library exports these 16 calls: `cublasLtCreate`,
`cublasLtDestroy`, `cublasLtMatrixLayoutCreate`,
`cublasLtMatrixLayoutDestroy`, `cublasLtMatrixLayoutSetAttribute`,
`cublasLtMatrixLayoutGetAttribute`, `cublasLtMatmulDescCreate`,
`cublasLtMatmulDescDestroy`, `cublasLtMatmulDescSetAttribute`,
`cublasLtMatmulDescGetAttribute`, `cublasLtMatmulPreferenceCreate`,
`cublasLtMatmulPreferenceDestroy`, `cublasLtMatmulPreferenceSetAttribute`,
`cublasLtMatmulPreferenceGetAttribute`, `cublasLtMatmulAlgoGetHeuristic`, and
`cublasLtMatmul`. Its GEMM path requires A/B to share FP32, FP16, or BF16 type;
C/D share an output type matching A/B or FP32. It uses FP32 accumulation and
host FP32 alpha/beta values. Supported layouts are 2D row-major or column-major
with leading dimensions, strided batches and single/zero-stride input
broadcast. Output batches cannot overlap; in-place C/D requires the same
layout descriptor, and omitted Cdesc uses Ddesc. The supported operation uses
the default epilogue and one zero-workspace heuristic algorithm. Other types,
compute modes, epilogues, pointer modes, batch modes, and algorithms are not
implemented. The cubin path can be overridden with
`NVK_CUBLASLT_GEMM_CUBIN`.

The operator graph guide in tests/ggml-graph/README.md includes an application
that calls ggml_backend_graph_compute. Use bin/compile-cu-object with official
CUDA headers, libdevice and the NVIDIA link and fatbin libraries to compile
external .cu translation units to native macOS objects on this host.

The command above runs the checked-in llama.cpp b12921 `scale.cu` FP32 cubin
directly through the Driver API. It checks 10 input/layout/stride/tail cases,
CPU-reference outputs, padding and guards. The `tests/llama-scale/` directory
also contains the source rebuild and wrapper reproduction materials. During
validation, the `ggml_cuda_op_scale` wrapper used real ggml tensors and
`scale_bias` values: 10 FP32 cases matched exactly (maximum absolute error 0)
and one 257-element BF16 case matched bit for bit. The wrapper test used the
default launch branch, a non-default stream, strict PTX/binary-version queries
(86/86 in 11 calls), `ggml-base`, and minimal context/device/PDL shims; it did
not link the full CUDA backend. This is not end-to-end llama.cpp CUDA or model
support. An unoptimized image with private stack use and text relocations
failed; the cause has not been isolated. The included
`tests/llama-scale/rebuild-scale.sh` rebuilds from the pinned upstream source
and requires its source checkout, official CUDA 12.9 headers/libdevice and
Linux compiler libraries, LLVM with NVPTX, plus the NVIDIA link/fatbin tools.

The optional C++ example uses NVIDIA cuDNN Frontend v1.33.0 headers with
cuDNN 9.28.1 and CUDA 12.9 headers, including CRT, CCCL and NVRTC headers.
From the extracted SDK, set FRONTEND_INCLUDE, CUDNN_INCLUDE and CUDA_INCLUDE
to those official include directories. Add -isystem for any separate CUDA
component include directories, then build and run:

  clang++ -std=c++17 -O2 tests/cudnn_frontend.cpp \
    -isystem "$FRONTEND_INCLUDE" -isystem "$CUDNN_INCLUDE" -isystem "$CUDA_INCLUDE" \
    -L"$PWD/bin" -lcudnn -lcudart -Wl,-rpath,@executable_path/bin -o frontend-example
  ./frontend-example

The official Frontend normalization example is included as
`tests/cudnn_norm_frontend.cpp`. In the source checkout, supply the same
official include directories through `CUDNN_FRONTEND_CPPFLAGS` and run:

  make -C cuda test-cudnn-norm-frontend \
    CUDNN_FRONTEND_CPPFLAGS="-isystem $FRONTEND_INCLUDE -isystem $CUDNN_INCLUDE -isystem $CUDA_INCLUDE"

The official Frontend backward normalization example is included as
`tests/cudnn_norm_backward_frontend.cpp`; build it with the same official
include flags using `make -C cuda test-cudnn-norm-backward-frontend`.

Run `bin/cudnn_sdpa` for the Backend SDPA forward and backward regression. The same source
exercises NVIDIA Frontend with `-DNVK_TEST_FRONTEND` and the official
headers, or through `make -C cuda test-cudnn-sdpa-frontend`.

The version queries identify this SDK's reference ABIs. The bundled headers
declare its supported entry points.

Optional Numba 0.59.1 @cuda.jit compilation

The SDK includes a limited libNVVM-compatible ABI adapter and the nvvm_compile
worker. Numba's LLVM NVVM IR is compiled with a native LLVM 21.1.8 build that
has NVPTX support, then the CUDA Driver linker uses NVIDIA nvJitLink 12.9.86
to produce an sm_86 cubin. The SDK does not bundle LLVM, NVIDIA's official
libdevice, nvJitLink, or Python packages. Use an isolated Python environment
with Numba 0.59.1 and NumPy, and supply these external paths:

- NVK_CUDA_LLVM_BIN: native LLVM 21.1.8 bin directory containing llvm-link, opt, and llc.
- NVK_CUDA_LIBDEVICE: official CUDA libdevice.10.bc.
- NVK_CUDA_NVJITLINK: compatible Linux x86_64 nvJitLink 12.9.86 library.
- NVK_CUDA_PYTHON: Python executable from the environment containing Numba 0.59.1.

From the extracted SDK directory, install Numba and run the mixed-type and
explicit libdevice tests:

  python3.9 -m venv .venv
  .venv/bin/python -m pip install 'numba==0.59.1' 'numpy<1.27'
  NVK_CUDA_LLVM_BIN="/path/to/llvm-21.1.8/bin" \
  NVK_CUDA_LIBDEVICE="/path/to/cuda/nvvm/libdevice/libdevice.10.bc" \
  NVK_CUDA_NVJITLINK="/path/to/libnvJitLink.so.12" \
  NVK_CUDA_PYTHON="$PWD/.venv/bin/python" \
    ./bin/numba-cuda-python tests/numba_jit.py --libdevice --nextafter

That test compiles and launches Numba kernels, checks a mixed float32/int32/
float64 CPU reference and guards, then exercises an explicit libdevice sin
call. Run the NVVM ABI smoke test with the same official libdevice file:

  NVK_CUDA_LLVM_BIN=/path/to/llvm/bin \
    ./bin/nvvm_abi --libdevice /path/to/cuda/nvvm/libdevice/libdevice.10.bc

Optional NVRTC compile and launch

The SDK provides a limited NVRTC-compatible ABI adapter. It loads the matching
official NVIDIA CUDA 12.9.86 Linux x86_64 NVRTC and builtins libraries from a
private user cache; those vendor binaries are not part of the SDK archive.
Populate or verify that cache with:

  ./bin/cache-nvrtc
  ./bin/cache-nvrtc --verify

The default cache is ~/Library/Caches/GeekAudio/NVK-CUDA/nvrtc-12.9.86.
The helper verifies the official wheel SHA-256 and each extracted library,
header and license. To use an already downloaded wheel or another cache path:

  ./bin/cache-nvrtc \
    --wheel /path/to/nvidia_cuda_nvrtc_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl
  ./bin/cache-nvrtc --cache-dir /path/to/nvrtc-12.9.86 --verify

For a custom compiler cache, set NVK_CUDA_LIBNVRTC and NVK_CUDA_NVRTC_BUILTINS
to the absolute paths of the matching libnvrtc.so.12 and libnvrtc-builtins.so.12.9.
The sm_86 CUBIN path loads the compiled image directly. Loading virtual PTX
requires the external nvJitLink library selected by NVK_CUDA_NVJITLINK.

The native smoke test exercises the NVRTC C ABI. The Numba test uses upstream
Numba 0.59.1 to compile CUDA C++ to PTX, load it through the Driver API, launch
on a stream, and check the result and guards. Run it through the existing
Numba wrapper, which creates a temporary CUDA_HOME alias for the SDK NVRTC
library:

  NVK_CUDA_LLVM_BIN="/path/to/llvm-21.1.8/bin" \
  NVK_CUDA_LIBDEVICE="/path/to/libdevice.10.bc" \
  NVK_CUDA_NVJITLINK="/path/to/libnvJitLink.so.12" \
  NVK_CUDA_PYTHON="$PWD/.venv/bin/python" \
    ./bin/numba-cuda-python tests/numba_nvrtc.py

Optional NVRTC device LTO and nvJitLink API

The SDK also provides limited local nvJitLink API wrappers. They load the
matching NVIDIA CUDA 12.9.86 Linux x86_64 library from a private user cache
through a sibling worker; the vendor library is not bundled. Populate or
verify its cache with:

  ./bin/cache-nvjitlink
  ./bin/cache-nvjitlink --verify

Check NVRTC architecture queries and two-module device-LTO output without
launching a GPU kernel:

  ./bin/nvrtc_lto
  ./bin/nvrtc_lto --emit-dir ./nvrtc-lto

The second command writes `caller.ltoir` and `callee.ltoir`. The public
nvJitLink client checks PTX linking, error logs, cubin execution and guards;
pass the generated LTOIR directory to exercise LTO linking as well:

  NVK_CUDA_NVJITLINK="$HOME/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12" \
    ./bin/nvjitlink_public
  NVK_CUDA_NVJITLINK="$HOME/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12" \
    ./bin/nvjitlink_public --lto-dir ./nvrtc-lto

To exercise the unmodified NVIDIA CUDA Samples v12.9 `jitLto.cpp` client,
provide its source from a v12.9 checkout. The verifier checks the pinned
source digest and all 4096 displayed FP32 results:

  python3 tests/verify_jit_lto_sample.py /path/to/cuda-samples-v12.9/jitLto.cpp

These vendor-dependent checks are opt-in and are not part of the default
`make test` suite.

To run the vector kernel through NVIDIA's original Linux x86_64 libNVVM,
provide the CUDA 12.9.86 library separately. The isolated worker loads it
through the SDK's ELF bridge. Select the virtual architecture before compiling
the IR and verify the original PTX target before submitting it to nvJitLink:

  NVK_CUDA_LIBNVVM=/path/to/libnvvm.so \
  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 \
    ./bin/nvvm_vector --arch compute_86 --expect-target sm_86

The vendor compiler's default virtual sm_52 cubin is not accepted by the
NVK renderers tested here. The type-58 R_CUDA_ABS47_34 external-call behavior
depends on the selected renderer. Use --require-external-call to require that
the external device function actually executes. To run Numba with NVIDIA's
original compiler, reuse the external paths above and run both libdevice and
nextafter checks:

  NVK_CUDA_LIBNVVM=/path/to/libnvvm.so \
  NVK_CUDA_LIBDEVICE=/path/to/libdevice.10.bc \
  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 \
    ./bin/numba-cuda-python tests/numba_jit.py --libdevice --nextafter

The split PTX linker test loads and launches the composed module, and checks
malformed input and bounded logs:

  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 ./bin/driver_link
  env -u NVK_CUDA_NVJITLINK ./bin/driver_link --expect-no-compiler

The separate `tests/numba_cuda.py` check still exercises Numba device arrays
with a prebuilt vector-add cubin and does not need the LLVM or NVVM compile
path. PTX module loading and driver linking need the separately supplied
NVK_CUDA_NVJITLINK library; these optional paths do not bundle or install
NVIDIA software.

EOF

if [[ -n $RENDERER_ARCHIVE ]]; then
    cat >> "$package_root/README.txt" <<'EOF'
Optional bundled NullMoth 3.1 renderer and relocation type 58

This package includes the official NullMoth v3.1 NVK renderer at
renderer/libvulkan_nouveau.dylib. With no explicit path or
CUDA_VK_ICD_LIBRARY override, the SDK selects that bundled renderer before the
system ICD. To select it explicitly for this test process, set:

  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 \
  CUDA_VK_ICD_LIBRARY="$PWD/renderer/libvulkan_nouveau.dylib" \
    ./bin/driver_link --require-external-call

On RTX 3080 / sm_86, the recorded installed ICD (SHA-256
3e9b18a02908c1c0a15a6753506a11c6f717558a0199c18ac6effc0e14f7b0c8) linked
this test's module but rejected its R_CUDA_ABS47_34 type-58 relocation at
import with CUDA_ERROR_INVALID_IMAGE. The bundled v3.1 renderer imported the
same linked module and passed all 67 CPU-reference values and guard checks. This proves
the tested external-call path only, not support for every CUDA cubin or CUDA
API. The environment setting affects only that process; this SDK package does
not install or replace the machine's system renderer. See
renderer/PROVENANCE.txt and renderer/licenses/ for the renderer source and
license records.

With NVIDIA's stock NVVM 12.9.86, official CUDA 12.9.86 libdevice, and Numba
0.59.1, the strict GPU test above passed on RTX 3080 / sm_86: all 259 sin
results had maximum absolute error 1.11e-16 with both guard values correct;
all 26 nextafter values matched bit for bit.

EOF
elif [[ -n $RENDERER_BUILD_DIR ]]; then
    cat >> "$package_root/README.txt" <<EOF
Self-built NVK renderer and hardware evidence

This package contains a renderer built from $self_renderer_source_project at
source revision $self_renderer_source_revision. It is a self-built fork binary,
not an official prebuilt NullMoth renderer. The packaged signed renderer SHA-256
is $self_renderer_sha256; the raw build SHA-256 is $self_renderer_raw_sha256.
Its runtime dependencies, exact build source inputs, builder script, Mesa base,
and Mesa/NullMoth/NAK licenses are kept under renderer/. The signed dylib was
reproduced from the raw build with the declared ad-hoc code-signing identity.

On RTX 3080 / sm_86, the recorded raw virtual sm_52 cubin was passed directly
to vector_add at four sizes with guards. Separately, nvvm_vector compiled
vendor NVVM IR, confirmed the original sm_52 target, and passed its 259-value
numerical test with guards. The cross-module external-call gate passed
$self_renderer_external_call_values CPU-reference values. Stock NVVM Numba libdevice sin passed
$self_renderer_numba_sin_count values with maximum absolute error
$self_renderer_numba_sin_error and guards intact; nextafter passed
$self_renderer_numba_nextafter_count values bit-for-bit. The original commands
and output are in renderer/tests/GPU-TESTS.txt; its SHA-256 is
$self_renderer_test_report_sha256.

Select this renderer explicitly for an individual process:

  CUDA_VK_ICD_LIBRARY="$PWD/renderer/libvulkan_nouveau.dylib" \\
    ./bin/driver_link --require-external-call

Recheck the bundled raw virtual sm_52 image and vendor NVVM target with your
external NVIDIA libraries:

  CUDA_VK_ICD_LIBRARY="$PWD/renderer/libvulkan_nouveau.dylib" \\
  NVK_CUDA_LIBNVVM=/path/to/libnvvm.so \\
  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 \\
    ./bin/nvvm_vector --expect-target sm_52
  CUDA_VK_ICD_LIBRARY="$PWD/renderer/libvulkan_nouveau.dylib" \\
    ./bin/vector_add ./renderer/tests/virtual52-sm86.cubin

The SDK does not replace or install a machine-wide renderer. The test evidence
proves only the listed hardware cases and does not establish support for every
CUDA binary or API.

EOF
else
    cat >> "$package_root/README.txt" <<'EOF'
This system-only variant falls back to the installed ICD when no explicit path
or CUDA_VK_ICD_LIBRARY override is set. Type-58 external-call support depends
on the renderer selected by that process. A separately packaged SDK can bundle
either the official NullMoth 3.1 renderer or a source-identified self-built
renderer.

The strict stock-NVVM Numba `--libdevice --nextafter` test requires a native
renderer that accepts the type-58 R_CUDA_ABS47_34 relocation. This system-only
package does not include that renderer. Use a bundled renderer variant or set
CUDA_VK_ICD_LIBRARY to an independently verified type-58-capable NVK renderer
for that process.

EOF
fi

cat >> "$package_root/README.txt" <<'EOF'

Build and licensing

This archive contains built libraries, matching headers, examples, tests,
fixtures, and checksums. It does not contain the driver source or CUDA compiler
toolchain. The root LICENSE governs this repository component.
licenses/macuda/LICENSE covers the separately identified macuda GEMM fixture.
licenses/zstd/LICENSE covers the Zstandard decoder used for CUDA fatbins.
See cuda/kernels/README.md and cuda/kernels/macuda/README.md for fixture
provenance and source details. tests/clang_host_stub.cu and
tests/clang_host_compat.h are the Clang host-launch source. tests/make_nvfatbin.c
and dlss/ contain the small helper's source; the NVIDIA fatbin and Clang PTX
fixtures are under cuda/kernels/. tests/legacy_argument_sizes.cu exercises the
legacy cudaSetupArgument/cudaLaunch path with 1, 2, 3 and 5-byte parameters.
cuda/kernels/rebuild-legacy-argument-sizes.sh can regenerate its sm_86 cubin
and fatbin from the checked-in PTX with compatible NVIDIA nvJitLink and nvFatbin
libraries.

Verify file integrity with:

  shasum -a 256 -c SHA256SUMS
EOF

for name in "${required_build_files[@]}"; do
    case "$name" in
        libcuda_nvk.dylib) component=libcuda ;;
        lib*_nvk.dylib) component=${name#lib}; component=${component%_nvk.dylib} ;;
        *) component=$name ;;
    esac
    codesign --force --sign - --identifier "org.geekaudio.nvk-cuda.$component" \
        "$package_root/bin/$name" >/dev/null
done

for name in "${required_build_files[@]}"; do
    path="$package_root/bin/$name"
    lipo "$path" -verify_arch x86_64 >/dev/null || fail "$name is not an x86_64 Mach-O file"
    codesign --verify --strict "$path" >/dev/null || fail "signature verification failed: $name"
    install_name=$(otool -D "$path" 2>/dev/null | sed -n '2s/^[[:space:]]*//p' || true)
    case "$name" in
        lib*_nvk.dylib)
            [[ $install_name == "@rpath/$name" ]] ||
                fail "$name has an unexpected install_name: ${install_name:-<none>}"
            ;;
    esac
    dependency_list=$(otool -L "$path" |
        sed -n '2,$s/^[[:space:]]*\([^ ]*\) .*/\1/p' |
        awk -v own="$install_name" '$1 != own { print $1 }')
    if printf '%s\n' "$dependency_list" | grep -q '@rpath/'; then
        otool -l "$path" | grep -q '@loader_path' ||
            fail "$name has @rpath dependencies but no relocatable @loader_path runpath"
    fi

    while IFS= read -r dependency; do
        case "$dependency" in
            /usr/lib/*|/System/Library/*)
                ;;
            @rpath/*)
                dependency_name=${dependency##*/}
                [[ -e $package_root/bin/$dependency_name ]] ||
                    fail "$name refers to an unbundled dylib: $dependency"
                ;;
            *)
                fail "$name has a non-portable dependency: $dependency"
                ;;
        esac
    done < <(otool -L "$path" | sed -n '2,$s/^[[:space:]]*\(.*\) (compatibility version.*$/\1/p')
done

(
    cd "$package_root"
    find . -type f ! -name SHA256SUMS -print | LC_ALL=C sort |
        while IFS= read -r relative_file; do
            shasum -a 256 "${relative_file#./}"
        done
) > "$package_root/SHA256SUMS"

(
    cd "$package_root"
    shasum -a 256 -c SHA256SUMS
) >/dev/null || fail 'staged content checksum verification failed'

COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata \
    -czf "$temporary_archive" -C "$stage" "$package_name"
tar -tzf "$temporary_archive" > "$stage/archive-files.txt" || fail 'cannot read generated archive'
if grep -E '(^|/)\._|(^|/)\.DS_Store$' "$stage/archive-files.txt" >/dev/null; then
    fail 'archive contains AppleDouble or Finder metadata'
fi
if ! grep -q "^$package_name/SHA256SUMS$" "$stage/archive-files.txt"; then
    fail 'archive is missing SHA256SUMS'
fi
for relative_file in \
    bin/compile-cu-object \
    bin/verify_host_entries.py \
    bin/libnvvm_nvk.dylib \
    bin/libnvvm.dylib \
    bin/libnvrtc_nvk.dylib \
    bin/libnvrtc.dylib \
    bin/libnvJitLink_nvk.dylib \
    bin/libnvJitLink.dylib \
    bin/libcupti_nvk.dylib \
    bin/libcupti.dylib \
    bin/cuda_kernel_trace_gpu \
    bin/cupti_runtime_driver_join_gpu \
    bin/nvvm_compile \
    bin/nvrtc_compile \
    bin/nvjitlink_worker \
    bin/nvrtc_compile_run \
    bin/nvrtc_extended_abi \
    bin/nvrtc_pch_artifact \
    bin/nvrtc_flow_callback \
    bin/nvrtc_type_name \
    bin/nvrtc_lto \
    bin/nvjitlink_public \
    bin/cache-nvrtc \
    bin/cache-nvjitlink \
    bin/nvvm_abi \
    bin/nvvm_vector \
    bin/driver_link \
    bin/driver_proc_address \
    bin/driver_library \
    bin/driver_module_introspection \
    bin/stream_metadata_identity_gpu \
    bin/stream_metadata_identity_gpu_ptds \
    bin/runtime_library \
    bin/driver_copy3d \
    bin/driver_copy3d_ptds \
    bin/driver_copy2d \
    bin/driver_copy2d_ptds \
    bin/driver_vmm \
    bin/runtime_graph_dependencies \
    bin/cuda_graph \
    bin/stream_capture_dependencies_cpu \
    bin/stream_capture_to_graph_cpu \
    bin/stream_capture_to_graph_rtx \
    bin/stream_capture_dependencies_resolver \
    bin/cuda_graph_clone \
    bin/cuda_graph_child \
    bin/cuda_graph_mutation \
    bin/cuda_graph_node_set_params \
    bin/cuda_graph_exec_kernel_params \
    bin/cuda_graph_kernel_node_params_gpu \
    bin/cuda_graph_kernel_node_params_runtime_gpu \
    bin/cuda_graph_exec_event_setters \
    bin/cuda_graph_node_enabled \
    bin/cuda_profiler_control \
    bin/cuda_device_discovery_threads \
    bin/cuda_host_function \
    bin/cuda_multihost_graph \
    bin/generic_address_spaces \
    bin/graph_dot \
    bin/memory_pools \
    tests/memory_pools.c \
    bin/graph_memory \
    tests/graph_memory.c \
    bin/cudnn_batchnorm \
    bin/cudnn_norm \
    bin/cudnn_norm_backward \
    bin/cudnn_sdpa \
    bin/cudnn_pooling \
    bin/libcublasLt_nvk.dylib \
    bin/libcublasLt.dylib \
    bin/cublaslt_matmul \
    bin/cublas_gemm_batched_ex \
    bin/cublas_strsm_batched \
    bin/cublas_geqrf_batched_gpu \
    bin/cublas_gels_batched_gpu \
    bin/cublas_dgemm_double_gpu \
    bin/cublas_complex_gemm_gpu \
    bin/ggml_scale_driver \
    tests/llama-scale/scale.sm_86.cubin \
    tests/llama-scale/LICENSE.llama.cpp \
    tests/cublaslt_matmul.c \
    tests/cublas_gemm_batched_ex.c \
    tests/cublas_strsm_batched.c \
    tests/cublas_geqrf_batched_gpu.c \
    tests/cublas_geqrf_batched_official_abi.c \
    tests/build_cublas_geqrf_batched_host_fixtures.sh \
    tests/cublas_gels_batched_gpu.c \
    tests/cublas_gels_batched_official_abi.c \
    tests/build_cublas_gels_batched_host_fixtures.sh \
    tests/cublas_dgemm_double_gpu.c \
    tests/cublas_complex_gemm_gpu.c \
    cuda/kernels/cublas/gemm_double.sm_86.cubin \
    cuda/kernels/cublas/gemm_complex.sm_86.cubin \
    bin/cublas_vectors \
    bin/cublas_reductions \
    bin/cublas_reductions_double \
    bin/cublas_complex_dot_gpu \
    bin/cublas_complex_gemv_gpu \
    bin/cublas_gemv_strided_batched_gpu \
    bin/cublas_trsm_typed_gpu \
    bin/cublas_lu_batched_gpu \
    tests/cublas_complex_gemv_gpu.c \
    tests/cublas_gemv_strided_batched_gpu.c \
    tests/cublas_trsm_typed_gpu.c \
    tests/cublas_trsm_typed_abi.c \
    tests/cublas_trsm_typed_oracle.c \
    tests/cublas_trsm_typed_oracle.h \
    tests/cublas_lu_batched_gpu.c \
    tests/cublas_lu_batched_official_abi.c \
    cuda/kernels/cublas/geqrf_batched_abi.h \
    cuda/kernels/cublas/geqrf_batched.cu \
    cuda/kernels/cublas/geqrf_batched.ptx \
    cuda/kernels/cublas/geqrf_batched.sm_86.cubin \
    cuda/kernels/cublas/rebuild_geqrf_batched.sh \
    cuda/kernels/cublas/gels_batched_abi.h \
    cuda/kernels/cublas/gels_batched.cu \
    cuda/kernels/cublas/gels_batched.ptx \
    cuda/kernels/cublas/gels_batched.sm_86.cubin \
    cuda/kernels/cublas/rebuild_gels_batched.sh \
    tests/cublas_complex_gemv_abi.c \
    cuda/kernels/cublas/gemv_complex.cu \
    cuda/kernels/cublas/gemv_complex_abi.h \
    cuda/kernels/cublas/gemv_complex.ptx \
    cuda/kernels/cublas/gemv_complex.sm_86.cubin \
    cuda/kernels/cublas/build_gemv_complex.sh \
    tests/cublas_complex_dot_gpu.c \
    tests/cublas_complex_dot_abi.c \
    cuda/kernels/cublas/reductions_complex_abi.h \
    cuda/kernels/cublas/reductions_complex.cu \
    cuda/kernels/cublas/reductions_complex.ptx \
    cuda/kernels/cublas/reductions_complex.sm_86.cubin \
    cuda/kernels/cublas/build_reductions_complex.sh \
    tests/cublas_vectors.c \
    tests/cublas_reductions.c \
    tests/cublas_reductions_double.c \
    cuda/kernels/cublas/vectors.cu \
    cuda/kernels/cublas/vectors_abi.h \
    cuda/kernels/cublas/vectors.ptx \
    cuda/kernels/cublas/vectors.sm_86.cubin \
    cuda/kernels/cublas/build_vectors.sh \
    bin/cublas_vectors_double \
    tests/cublas_vectors_double.c \
    cuda/kernels/cublas/vectors_double_abi.h \
    cuda/kernels/cublas/vectors_double.cu \
    cuda/kernels/cublas/vectors_double.ptx \
    cuda/kernels/cublas/vectors_double.sm_86.cubin \
    cuda/kernels/cublas/build_vectors_double.sh \
    cuda/kernels/cublas/reductions_abi.h \
    cuda/kernels/cublas/reductions_double_abi.h \
    cuda/kernels/cublas/reductions_double.cu \
    cuda/kernels/cublas/reductions_double.ptx \
    cuda/kernels/cublas/reductions_double.sm_86.cubin \
    cuda/kernels/cublas/build_reductions_double.sh \
    cuda/kernels/cublas/reductions.cu \
    cuda/kernels/cublas/reductions.ptx \
    cuda/kernels/cublas/reductions.sm_86.cubin \
    cuda/kernels/cublas/build_reductions.sh \
    include/cublasLt.h \
    bin/libcusparse_nvk.dylib \
    bin/cusparse_spmv \
    bin/cusparse_spmm \
    include/cusparse.h \
    include/library_types.h \
    tests/cusparse_spmv.c \
    tests/cusparse_spmm.c \
    tests/cusparse_test_util.h \
    bin/cusparse_coo \
    tests/cusparse_coo.c \
    cuda/kernels/cusparse/coo_abi.h \
    cuda/kernels/cusparse/spmv_coo.cu \
    cuda/kernels/cusparse/spmv_coo.ptx \
    cuda/kernels/cusparse/spmv_coo.sm_86.cubin \
    cuda/kernels/cusparse/spmm_coo.cu \
    cuda/kernels/cusparse/spmm_coo.ptx \
    cuda/kernels/cusparse/spmm_coo.sm_86.cubin \
    cuda/kernels/cusparse/rebuild-coo.sh \
    bin/cusparse_spsv \
    bin/cusparse_legacy_gpu \
    bin/cusparse_csrgeam2_gpu \
    bin/cusparse_bsrmm_gpu \
    bin/cusparse_bsrsv2_gpu \
    bin/cusparse_bsrsv2_complex_gpu \
    bin/cusparse_bsrsm2_gpu \
    bin/cusparse_bsrsv2_oracle_test \
    bin/cusparse_legacy_sort_gpu \
    bin/cusparse_legacy_csr_sort_gpu \
    bin/cusparse_spsm_gpu \
    bin/cusparse_sddmm_gpu \
    tests/cusparse_legacy_gpu.c \
    tests/cusparse_csrgeam2_gpu.c \
    tests/cusparse_csrgeam2_official_abi.c \
    tests/cusparse_csrgeam2_oracle.c \
    tests/cusparse_csrgeam2_oracle.h \
    tests/cusparse_csrgeam2_oracle_test.c \
    tests/run_cusparse_csrgeam2_static_fixtures.sh \
    tests/cusparse_bsrmm_gpu.c \
    tests/cusparse_bsrmm_official_abi.c \
    tests/cusparse_bsrmm_oracle.c \
    tests/cusparse_bsrmm_oracle.h \
    tests/cusparse_bsrmm_oracle_test.c \
    tests/cusparse_bsrsv2_gpu.c \
    tests/cusparse_bsrsv2_complex_gpu.c \
    tests/cusparse_bsrsm2_gpu.c \
    tests/cusparse_bsrsm2_official_abi.c \
    tests/cusparse_bsrsm2_oracle.py \
    tests/cusparse_bsrsv2_complex_oracle.py \
    tests/cusparse_bsrsv2_official_abi.c \
    tests/cusparse_bsrsv2_oracle.c \
    tests/cusparse_bsrsv2_oracle.h \
    tests/cusparse_bsrsv2_oracle_test.c \
    tests/run_cusparse_bsrsv2_static_fixtures.sh \
    tests/cusparse_legacy_sort_gpu.c \
    tests/cusparse_legacy_csr_sort_gpu.c \
    tests/cusparse_legacy_csr_sort_official_abi.c \
    tests/cusparse_legacy_csr_sort_cpu.c \
    tests/cusparse_spsm_gpu.c \
    tests/cusparse_spsm_official_abi.c \
    tests/cusparse_spsm_oracle.c \
    tests/cusparse_spsm_oracle.h \
    tests/cusparse_spsm_oracle_test.c \
    cuda/cusparse_spsm.c \
    cuda/cusparse_bsrmm.c \
    cuda/cusparse_bsrsv2.c \
    cuda/cusparse_bsrsm2.c \
    cuda/kernels/cusparse/legacy_sort.sm_86.cubin \
    cuda/kernels/cusparse/legacy.sm_86.cubin \
    cuda/kernels/cusparse/bsrmm_expand.cu \
    cuda/kernels/cusparse/bsr_product_abi.h \
    cuda/kernels/cusparse/bsrmm_expand.sm_86.ptx \
    cuda/kernels/cusparse/bsrmm_expand.sm_86.cubin \
    cuda/kernels/cusparse/rebuild-bsrmm.sh \
    cuda/kernels/cusparse/bsrsv2.cu \
    cuda/kernels/cusparse/bsrsv2_abi.h \
    cuda/kernels/cusparse/bsrsv2.ptx \
    cuda/kernels/cusparse/bsrsv2.sm_86.cubin \
    cuda/kernels/cusparse/rebuild-bsrsv2.sh \
    cuda/kernels/cusparse/bsrsv2_complex.cu \
    cuda/kernels/cusparse/bsrsv2_complex_abi.h \
    cuda/kernels/cusparse/bsrsv2_complex.ptx \
    cuda/kernels/cusparse/bsrsv2_complex.sm_86.cubin \
    cuda/kernels/cusparse/rebuild-bsrsv2-complex.sh \
    cuda/kernels/cusparse/bsrsm2.cu \
    cuda/kernels/cusparse/bsrsm2_abi.h \
    cuda/kernels/cusparse/bsrsm2.ptx \
    cuda/kernels/cusparse/bsrsm2.sm_86.cubin \
    cuda/kernels/cusparse/rebuild-bsrsm2.sh \
    tests/cusparse_sddmm_gpu.c \
    cuda/kernels/cusparse/sddmm.sm_86.cubin \
    tests/cusparse_spsv.c \
    cuda/kernels/cusparse/spsv_abi.h \
    cuda/kernels/cusparse/spsv.cu \
    cuda/kernels/cusparse/spsv.ptx \
    cuda/kernels/cusparse/spsv.sm_86.cubin \
    cuda/kernels/cusparse/rebuild-spsv.sh \
    bin/cusparse_spgemm \
    tests/cusparse_spgemm.c \
    cuda/kernels/cusparse/spgemm_abi.h \
    cuda/kernels/cusparse/spgemm.cu \
    cuda/kernels/cusparse/spgemm.ptx \
    cuda/kernels/cusparse/spgemm.sm_86.cubin \
    cuda/kernels/cusparse/rebuild-spgemm.sh \
    cuda/cusparse_api.c \
    cuda/kernels/cusparse/spmv.cu \
    cuda/kernels/cusparse/spmv_abi.h \
    cuda/kernels/cusparse/spmv.ptx \
    cuda/kernels/cusparse/spmv.sm_86.cubin \
    cuda/kernels/cusparse/spmm.cu \
    cuda/kernels/cusparse/spmm_abi.h \
    cuda/kernels/cusparse/spmm.ptx \
    cuda/kernels/cusparse/spmm.sm_86.cubin \
    cuda/kernels/cusparse/sparse_device.cuh \
    cuda/kernels/cusparse/README.md \
    cuda/kernels/cusparse/rebuild-spmv.sh \
    bin/libcurand_nvk.dylib \
    bin/libcurand.dylib \
    bin/curand_philox \
    include/curand.h \
    tests/curand_philox.c \
    cuda/curand_api.c \
    cuda/kernels/curand/curand_philox.cu \
    cuda/kernels/curand/curand_philox.ptx \
    cuda/kernels/curand/curand_philox.sm_86.cubin \
    cuda/kernels/curand/curand_philox_abi.h \
    cuda/kernels/curand/rebuild.sh \
    bin/pitched_copy3d \
    bin/pitched_copy3d_ptds \
    tests/pitched_copy3d.c \
    bin/pitched_memset \
    bin/pitched_memset_ptds \
    bin/driver_memset_16_32 \
    bin/driver_memset_16_32_ptds \
    bin/cuda_graph_memset_nodes \
    tests/pitched_memset.c \
    bin/libcusolver_nvk.dylib \
    bin/libcusolver.dylib \
    bin/cusolver_cholesky \
    bin/cusolver_cholesky_batched_gpu \
    bin/cusolver_complex_cholesky_gpu \
    bin/cusolver_potri \
    bin/cusolver_lu \
    bin/cusolver_complex_lu_gpu \
    bin/cusolver_qr \
    bin/cusolver_xgeqrf_generic_gpu \
    bin/cusolver_complex_geqrf_gpu \
    bin/cusolver_complex_ungqr_gpu \
    bin/cusolver_complex_unmqr_gpu \
    bin/cusolver_complex_gesvd_gpu \
    bin/cusolver_gesvda_gpu \
    bin/cusolver_sytrs_gpu \
    bin/cusolver_gesvdj_gpu \
    bin/cusolver_gesvda_oracle_test \
    bin/cusolver_orgqr \
    bin/cusolver_ormqr \
    bin/cusolver_gesvd_gpu \
    include/cusolver_common.h \
    include/cusolverDn.h \
    tests/cusolver_cholesky.c \
    tests/cusolver_cholesky_batched_gpu.c \
    tests/cusolver_complex_cholesky_gpu.c \
    tests/cusolver_complex_cholesky_official_abi.c \
    tests/cusolver_complex_cholesky_oracle.c \
    tests/cusolver_complex_cholesky_oracle.h \
    tests/cusolver_complex_cholesky_oracle_test.c \
    tests/run_cusolver_complex_cholesky_static_fixtures.sh \
    tests/cusolver_potri.c \
    tests/cusolver_lu.c \
    tests/cusolver_complex_lu_gpu.c \
    tests/cusolver_complex_lu_official_abi.c \
    tests/cusolver_complex_lu_oracle.c \
    tests/cusolver_complex_lu_oracle.h \
    tests/cusolver_complex_lu_oracle_test.c \
    tests/cusolver_qr.c \
    tests/cusolver_xgeqrf_generic_gpu.c \
    tests/cusolver_xgeqrf_generic_official_abi.c \
    tests/cusolver_xgeqrf_generic_oracle.c \
    tests/cusolver_xgeqrf_generic_oracle.h \
    tests/cusolver_xgeqrf_generic_oracle_test.c \
    tests/cusolver_complex_geqrf_gpu.c \
    tests/cusolver_complex_ungqr_gpu.c \
    tests/cusolver_complex_ungqr_official_abi.c \
    tests/cusolver_complex_ungqr_oracle.c \
    tests/cusolver_complex_ungqr_oracle.h \
    tests/cusolver_complex_ungqr_oracle_test.c \
    tests/run_cusolver_complex_ungqr_static_fixtures.sh \
    tests/cusolver_complex_unmqr_gpu.c \
    tests/cusolver_complex_unmqr_official_abi.c \
    tests/cusolver_complex_unmqr_oracle.c \
    tests/cusolver_complex_unmqr_oracle.h \
    tests/cusolver_complex_unmqr_oracle_test.c \
    tests/cusolver_complex_gesvd_gpu.c \
    tests/cusolver_complex_gesvd_official_abi.c \
    tests/cusolver_complex_gesvd_oracle.py \
    tests/run_cusolver_complex_gesvd_static_fixtures.sh \
    tests/run_cusolver_complex_geqrf_static_fixtures.sh \
    tests/cusolver_complex_geqrf_official_abi.c \
    tests/cusolver_complex_geqrf_oracle.c \
    tests/cusolver_complex_geqrf_oracle.h \
    tests/cusolver_complex_geqrf_oracle_test.c \
    tests/cusolver_gesvda_gpu.c \
    tests/cusolver_sytrs_gpu.c \
    tests/cusolver_gesvdj_gpu.c \
    tests/cusolver_gesvdj_official_abi.c \
    tests/cusolver_gesvdj_oracle_test.py \
    tests/run_cusolver_gesvdj_static_fixtures.sh \
    tests/cusolver_sytrf_cpu_test.c \
    tests/cusolver_sytrf_kernel_oracle.cpp \
    tests/cusolver_sytrf_abi_fixture.c \
    tests/cusolver_gesvda_official_abi.c \
    tests/cusolver_gesvda_oracle.c \
    tests/cusolver_gesvda_oracle.h \
    tests/cusolver_gesvda_oracle_test.c \
    tests/run_cusolver_gesvda_static_fixtures.sh \
    tests/cusolver_orgqr.c \
    tests/cusolver_ormqr.c \
    tests/cusolver_gesvd_gpu.c \
    tests/cusolver_gesvd_official_abi.c \
    tests/cusolver_gesvd_oracle.py \
    tests/run_cusolver_gesvd_static_fixtures.sh \
    cuda/cusolver_api.c \
    cuda/cusolver_gesvdj_impl.inc \
    cuda/kernels/cusolver/cholesky.cu \
    cuda/kernels/cusolver/cholesky_abi.h \
    cuda/kernels/cusolver/cholesky.ptx \
    cuda/kernels/cusolver/cholesky.sm_86.cubin \
    cuda/kernels/cusolver/README.md \
    cuda/kernels/cusolver/rebuild-cholesky.sh \
    cuda/kernels/cusolver/complex_cholesky.cu \
    cuda/kernels/cusolver/complex_cholesky.ptx \
    cuda/kernels/cusolver/complex_cholesky.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-complex-cholesky.sh \
    cuda/kernels/cusolver/potri_abi.h \
    cuda/kernels/cusolver/potri.cu \
    cuda/kernels/cusolver/potri.ptx \
    cuda/kernels/cusolver/potri.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-potri.sh \
    cuda/kernels/cusolver/lu.cu \
    cuda/kernels/cusolver/lu_abi.h \
    cuda/kernels/cusolver/lu.ptx \
    cuda/kernels/cusolver/lu.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-lu.sh \
    cuda/kernels/cusolver/geqrf_abi.h \
    cuda/kernels/cusolver/geqrf.cu \
    cuda/kernels/cusolver/geqrf.ptx \
    cuda/kernels/cusolver/geqrf.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-geqrf.sh \
    cuda/kernels/cusolver/complex_geqrf.cu \
    cuda/kernels/cusolver/complex_geqrf.ptx \
    cuda/kernels/cusolver/complex_geqrf.sm_86.cubin \
    cuda/kernels/cusolver/complex_ungqr.cu \
    cuda/kernels/cusolver/complex_ungqr.ptx \
    cuda/kernels/cusolver/complex_ungqr.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-complex-ungqr.sh \
    cuda/kernels/cusolver/complex_unmqr_abi.h \
    cuda/kernels/cusolver/complex_unmqr.cu \
    cuda/kernels/cusolver/complex_unmqr.ptx \
    cuda/kernels/cusolver/complex_unmqr.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-complex-unmqr.sh \
    cuda/kernels/cusolver/eigen_abi.h \
    cuda/kernels/cusolver/eigen.cu \
    cuda/kernels/cusolver/eigen.ptx \
    cuda/kernels/cusolver/eigen.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-eigen.sh \
    cuda/kernels/cusolver/complex_gesvd_abi.h \
    cuda/kernels/cusolver/complex_gesvd.cu \
    cuda/kernels/cusolver/complex_gesvd.ptx \
    cuda/kernels/cusolver/complex_gesvd.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-complex-gesvd.sh \
    cuda/kernels/cusolver/gesvda_abi.h \
    cuda/kernels/cusolver/gesvda.cu \
    cuda/kernels/cusolver/gesvda.ptx \
    cuda/kernels/cusolver/gesvda.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-gesvda.sh \
    cuda/kernels/cusolver/sytrf_abi.h \
    cuda/kernels/cusolver/sytrf.cu \
    cuda/kernels/cusolver/sytrf.ptx \
    cuda/kernels/cusolver/sytrf.sm_86.cubin \
    cuda/kernels/cusolver/sytrs_abi.h \
    cuda/kernels/cusolver/sytrs.cu \
    cuda/kernels/cusolver/sytrs.ptx \
    cuda/kernels/cusolver/sytrs.sm_86.cubin \
    cuda/kernels/cusolver/sytrf_host.c \
    cuda/kernels/cusolver/sytrf_host.h \
    cuda/kernels/cusolver/rebuild-sytrf.sh \
    cuda/kernels/cusolver/rebuild-sytrs.sh \
    cuda/kernels/cusolver/gesvdj.cu \
    cuda/kernels/cusolver/gesvdj_abi.h \
    cuda/kernels/cusolver/gesvdj.ptx \
    cuda/kernels/cusolver/gesvdj.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-gesvdj.sh \
    cuda/kernels/cusolver/rebuild-complex-geqrf.sh \
    cuda/kernels/cusolver/orgqr_abi.h \
    cuda/kernels/cusolver/orgqr.cu \
    cuda/kernels/cusolver/orgqr.ptx \
    cuda/kernels/cusolver/orgqr.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-orgqr.sh \
    cuda/kernels/cusolver/ormqr_abi.h \
    cuda/kernels/cusolver/ormqr.cu \
    cuda/kernels/cusolver/ormqr.ptx \
    cuda/kernels/cusolver/ormqr.sm_86.cubin \
    cuda/kernels/cusolver/gesvd_abi.h \
    cuda/kernels/cusolver/gesvd.cu \
    cuda/kernels/cusolver/gesvd.ptx \
    cuda/kernels/cusolver/gesvd.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-ormqr.sh \
    include/cublas_v2.h \
    cuda/kernels/cublaslt/README.md \
    cuda/kernels/cublaslt/gemm.cu \
    cuda/kernels/cublaslt/gemm_abi.h \
    cuda/kernels/cublaslt/gemm.ptx \
    cuda/kernels/cublaslt/gemm.sm_86.cubin \
    cuda/kernels/cublaslt/gemm_batched_ptrarray_abi.h \
    cuda/kernels/cublaslt/gemm_batched_ptrarray.cu \
    cuda/kernels/cublaslt/gemm_batched_ptrarray.ptx \
    cuda/kernels/cublaslt/gemm_batched_ptrarray.sm_86.cubin \
    cuda/kernels/cublaslt/gemm_batched_ptrarray_abi.h \
    cuda/kernels/cublaslt/gemm_device_helpers.h \
    cuda/kernels/cublaslt/gemm_type_codes.h \
    cuda/kernels/cublaslt/build_ptrarray_ptx.sh \
    cuda/kernels/cublaslt/build_ptrarray_cubin.sh \
    cuda/kernels/cublaslt/rebuild_ptrarray.sh \
    cuda/kernels/cublaslt/verify_cubin.py \
    cuda/kernels/cublas/README.md \
    cuda/kernels/cublas/strsm_batched_abi.h \
    cuda/kernels/cublas/strsm_batched.cu \
    cuda/kernels/cublas/strsm_batched.ptx \
    cuda/kernels/cublas/strsm_batched.sm_86.cubin \
    cuda/kernels/cublas/trsm_typed.cu \
    cuda/kernels/cublas/trsm_typed_abi.h \
    cuda/kernels/cublas/trsm_typed.ptx \
    cuda/kernels/cublas/trsm_typed.sm_86.cubin \
    cuda/kernels/cublas/build_trsm_typed.sh \
    cuda/kernels/cublas/lu_batched.cu \
    cuda/kernels/cublas/lu_batched_abi.h \
    cuda/kernels/cublas/lu_batched.ptx \
    cuda/kernels/cublas/lu_batched.sm_86.cubin \
    cuda/kernels/cublas/rebuild_lu_batched.sh \
    cuda/kernels/cublas/build_strsm_ptx.sh \
    cuda/kernels/cublas/build_strsm_cubin.sh \
    cuda/kernels/cublas/rebuild_strsm.sh \
    bin/cudnn_backward \
    bin/cudnn_graph \
    bin/cudnn_softmax \
    bin/cudnn_activation \
    bin/cudnn_metadata \
    bin/cudnn_rnn_descriptor \
    bin/cudnn_rnn_lstm_f32_cuda \
    bin/cudnn_rnn_lstm_training_f32_cuda \
    bin/cudnn_reorder_filter_gpu \
    bin/cudnn_graph_cuda \
    bin/cudnn_spatial_transformer_gpu \
    bin/cudnn_runtime_error \
    bin/cudnn_gnn_agg_simple_cuda \
    bin/cudnn_gnn_mha_gat_cuda \
    bin/cudnn_gnn_mha_gat_backward_cuda \
    bin/cudnn_gnn_mha_gat_v2_cuda \
    bin/cudnn_gnn_mha_gat_v2_backward_cuda \
    bin/cudnn_attn_f32_gpu_regression \
    bin/cudnn_mha_training_f32_gpu_regression \
    bin/cudnn_mha_training_projected_f32_gpu_regression \
    bin/cudnn_b2b_causal_conv1d_gpu \
    bin/cudnn_fft_causal_conv1d_gpu \
    bin/cudnn_fft_causal_conv1d_backward_gpu \
    bin/cudnn_longfft_causal_conv1d_size_query \
    bin/cudnn_longfft_causal_conv1d_gpu \
    bin/cudnn_legacy_fusedops_bn_finalize_gpu \
    bin/cudnn_rnn_tanh_f32_cuda \
    bin/cudnn_rnn_tanh_training_f32_cuda \
    bin/cudnn_rnn_dynamic_f32_cuda \
    bin/cudnn_gnn_agg_maxmin_cuda \
    bin/cudnn_ctc_gpu_regression \
    bin/cudnn_causal_conv1d_gpu_regression \
    bin/cudnn_causal_conv1d_nwh_gpu_regression \
    bin/cudnn_seq_data \
    bin/cudnn_error_callback \
    bin/cudnn_transform_tensor \
    bin/cudnn_transform_tensor_ex \
    bin/cudnn_derive_filter_regression \
    bin/cudnn_folded_conv_backward_data_probe \
    bin/cudnn_conv2d_backward_fft_gpu \
    bin/cudnn_im2col \
    bin/cudnn_normalization \
    bin/cudnn_lrn_reference \
    bin/cudnn_divnorm_cpu_oracle \
    bin/cudnn_divnorm_gpu \
    bin/cudnn_reduce \
    bin/cudnn_reduce_half_float \
    bin/cudnn_dropout \
    bin/cudnn_batchnorm_ex \
    bin/cudnn_batchnorm_training_mixed_gpu \
    bin/cudnn_batchnorm_inference_mixed_gpu \
    bin/cudnn_convolution_bias_activation \
    include/cudnn_graph.h \
    include/cudnn_backend.h \
    include/nvvm.h \
    include/nvrtc.h \
    include/nvJitLink.h \
    bin/numba-cuda-python \
    tests/numba_jit.py \
    tests/numba_nvrtc.py \
    tests/nvrtc_lto.c \
    tests/nvjitlink_public.c \
    tests/verify_jit_lto_sample.py \
    tests/nvvm_compile.c \
    tests/nvvm_vector.c \
    tests/driver_link.c \
    cuda/driver_entrypoints.c \
    cuda/driver_copy3d.c \
    tests/driver_proc_address.c \
    tests/driver_library.c \
    tests/driver_module_introspection.c \
    tests/driver_memset_16_32.c \
    tests/cuda_graph_memset_nodes.c \
    tests/runtime_library.c \
    tests/driver_copy3d.c \
    tests/driver_copy2d.c \
    tests/device_globals/README.md \
    tests/device_globals/device_globals_probe.ptx \
    tests/device_globals/driver_device_globals.c \
    tests/device_globals/runtime_device_globals.cu \
    tests/device_globals/build_probe.sh \
    tests/device_globals/build_driver_probe.sh \
    tests/driver_vmm.c \
    tests/runtime_graph_dependencies.c \
    tests/cuda_graph.c \
    tests/stream_capture_dependencies_cpu.c \
    tests/stream_capture_to_graph_cpu.c \
    tests/stream_capture_to_graph_rtx.c \
    tests/stream_capture_dependencies_resolver.c \
    tests/stream_capture_dependencies_subset_abi.c \
    tests/stream_capture_dependencies_official_abi.c \
    tests/cuda_graph_clone.c \
    tests/cuda_graph_mutation.c \
    tests/cuda_graph_node_set_params.c \
    tests/cuda_graph_exec_kernel_params.c \
    tests/cuda_graph_kernel_node_params_gpu.c \
    tests/cuda_graph_kernel_node_params_runtime_gpu.cpp \
    tests/cuda_graph_kernel_node_params_runtime_host.c \
    tests/cuda_graph_runtime_kernel_node_params_official_abi.c \
    tests/cuda_graph_exec_event_setters.c \
    tests/cuda_graph_node_enabled.c \
    tests/cuda_graph_exec_kernel_params_abi.c \
    tests/cuda_graph_exec_event_setters_abi.c \
    tests/cuda_graph_node_params_abi.c \
    tests/graph_dot.c \
    cuda/cuda_graph.c \
    cuda/cuda_graph_internal.h \
    cuda/cuda_launch_params_internal.h \
    cuda/stream_capture_dependencies_internal.h \
    include/cuda_profiler_api.h \
    include/cupti.h \
    include/cupti_activity.h \
    include/cupti_result.h \
    include/cupti_version.h \
    tests/cuda_kernel_trace_gpu.c \
    tests/cupti_runtime_driver_join_gpu.c \
    tests/cupti_activity_abi.c \
    cuda/cupti_activity_bridge.h \
    cuda/kernel_trace_record.h \
    cuda/cuda_user_object.c \
    cuda/cuda_user_object.h \
    cuda/runtime_user_object.c \
    cuda/context_local_storage.c \
    cuda/context_local_storage.h \
    cuda/driver_state_lock.c \
    cuda/driver_state_lock.h \
    cuda/context_thread_state.c \
    cuda/context_thread_state.h \
    cuda/stream_metadata_ids.h \
    cuda/init_coordinator.h \
    tests/cuda_user_object_host.c \
    tests/cuda_graph_user_object_host.c \
    tests/cuda_graph_packed_extra_official_abi.c \
    tests/cuda_graph_kernel_node_params_official_abi.c \
    tests/cuda_graph_add_kernel_runtime_host.c \
    tests/cuda_user_object_abi.c \
    tests/cuda_user_object_runtime_abi.c \
    tests/cuda_user_object_runtime_local_abi.cpp \
    tests/context_local_storage_cpu.c \
    tests/cuda_profiler_control.c \
    tests/cuda_device_discovery_threads.c \
    tests/cuda_host_function.c \
    tests/cuda_multihost_graph.c \
    tests/generic_address_spaces.c \
    cuda/kernels/generic_address_spaces.ptx \
    cuda/kernels/generic_address_spaces.sm_86.cubin \
    tests/init_coordinator_host.c \
    tests/run_init_coordinator_host.sh \
    tests/context_thread_state_host.c \
    tests/runtime_context_destroyed_error_host.c \
    tests/run_context_thread_state_host.sh \
    tests/stream_metadata_ids_cpu.c \
    tests/stream_metadata_local_driver_abi.c \
    tests/stream_metadata_local_runtime_abi.c \
    tests/stream_metadata_cuda129_typedefs.c \
    tests/run_stream_metadata_cpu.sh \
    tests/stream_metadata_identity_gpu.c \
    cuda/nvrtc_api.c \
    cuda/nvrtc_transport.c \
    cuda/nvrtc_compile_internal.h \
    cuda/nvrtc_wire.h \
    cuda/kernels/nvrtc_compile.c \
    cuda/kernels/nvrtc_vendor.c \
    cuda/kernels/nvrtc_vendor.h \
    cuda/nvjitlink_api.c \
    cuda/nvjitlink_transport.c \
    cuda/nvjitlink_internal.h \
    cuda/nvjitlink_wire.h \
    cuda/kernels/nvjitlink_worker.c \
    cuda/kernels/nvvm_locale.c \
    cuda/kernels/nvvm_locale.h \
    tests/nvrtc_compile_run.c \
    tests/nvrtc_extended_abi.c \
    tests/nvrtc_pch_artifact.c \
    tests/nvrtc_flow_callback.c \
    tests/nvrtc_type_name.cpp \
    tests/cudnn_graph.c \
    tests/cudnn_norm.c \
    tests/cudnn_norm_backward.c \
    tests/cudnn_sdpa.cpp \
    tests/cudnn_softmax.c \
    tests/cudnn_activation.c \
    tests/cudnn_metadata.c \
    tests/cudnn_rnn_descriptor.c \
    cuda/cudnn_api_lock.h \
    tests/cudnn_rnn_lstm_f32_cuda.c \
    tests/cudnn_rnn_lstm_training_f32_cuda.c \
    tests/cudnn_reorder_filter_gpu.c \
    cuda/kernels/cudnn/rnn_lstm_f32.sm_86.cubin \
    cuda/kernels/cudnn/rnn_lstm_backward_f32.sm_86.cubin \
    tests/cudnn_graph_cuda.c \
    tests/cudnn_spatial_transformer_gpu.c \
    tests/cudnn_runtime_error.c \
    tests/cudnn_gnn_agg_simple_cuda.c \
    tests/cudnn_gnn_mha_gat_cuda.c \
    tests/cudnn_gnn_mha_gat_backward_cuda.c \
    tests/cudnn_gnn_mha_gat_backward_local_abi.c \
    tests/cudnn_gnn_mha_gat_backward_official_abi.c \
    tests/cudnn_gnn_mha_gat_backward_oracle.c \
    tests/cudnn_gnn_mha_gat_backward_oracle.h \
    tests/cudnn_gnn_mha_gat_backward_oracle_test.c \
    include/cudnn_gnn_mha_gat_backward.h \
    cuda/cudnn_gnn_mha_gat_backward.c \
    cuda/kernels/cudnn/gnn_mha_gat_backward_f32.cu \
    cuda/kernels/cudnn/gnn_mha_gat_backward_f32_abi.h \
    cuda/kernels/cudnn/gnn_mha_gat_backward_f32.ptx \
    cuda/kernels/cudnn/gnn_mha_gat_backward_f32.sm_86.cubin \
    cuda/kernels/cudnn/build_gnn_mha_gat_backward_f32_ptx.sh \
    cuda/kernels/cudnn/build_gnn_mha_gat_backward_f32_cubin.sh \
    tests/cudnn_gnn_mha_gat_v2_cuda.c \
    tests/cudnn_gnn_mha_gat_v2_local_abi.c \
    tests/cudnn_gnn_mha_gat_v2_official_abi.c \
    tests/cudnn_gnn_mha_gat_v2_oracle.c \
    tests/cudnn_gnn_mha_gat_v2_oracle.h \
    tests/cudnn_gnn_mha_gat_v2_oracle_test.c \
    include/cudnn_gnn_mha_gat_v2.h \
    cuda/cudnn_gnn_mha_gat_v2.c \
    cuda/kernels/cudnn/gnn_mha_gat_v2_f32.cu \
    cuda/kernels/cudnn/gnn_mha_gat_v2_f32.ptx \
    cuda/kernels/cudnn/gnn_mha_gat_v2_f32.sm_86.cubin \
    cuda/kernels/cudnn/gnn_mha_gat_v2_f32_abi.h \
    cuda/kernels/cudnn/build_gnn_mha_gat_v2_f32_ptx.sh \
    cuda/kernels/cudnn/build_gnn_mha_gat_v2_f32_cubin.sh \
    tests/cudnn_gnn_mha_gat_v2_backward_cuda.c \
    tests/cudnn_gnn_mha_gat_v2_backward_local_abi.c \
    tests/cudnn_gnn_mha_gat_v2_backward_official_abi.c \
    tests/cudnn_gnn_mha_gat_v2_backward_oracle.c \
    tests/cudnn_gnn_mha_gat_v2_backward_oracle.h \
    tests/cudnn_gnn_mha_gat_v2_backward_oracle_test.c \
    include/cudnn_gnn_mha_gat_v2_backward.h \
    cuda/cudnn_gnn_mha_gat_v2_backward.c \
    cuda/kernels/cudnn/gnn_mha_gat_v2_backward_f32.cu \
    cuda/kernels/cudnn/gnn_mha_gat_v2_backward_f32.ptx \
    cuda/kernels/cudnn/gnn_mha_gat_v2_backward_f32.sm_86.cubin \
    cuda/kernels/cudnn/gnn_mha_gat_v2_backward_f32_abi.h \
    cuda/kernels/cudnn/build_gnn_mha_gat_v2_backward_f32_ptx.sh \
    cuda/kernels/cudnn/build_gnn_mha_gat_v2_backward_f32_cubin.sh \
    include/cudnn_attn.h \
    cuda/cudnn_attn.c \
    tests/cudnn_attn_f32_gpu_regression.c \
    tests/cudnn_attn_f32_oracle.c \
    tests/cudnn_attn_f32_oracle.h \
    tests/cudnn_attn_f32_oracle_test.c \
    tests/cudnn_attn_official_abi.c \
    tests/run_cudnn_attn_f32_gpu_regression.sh \
    cuda/cudnn_attn_training.c \
    cuda/cudnn_attn_training_internal.h \
    cuda/kernels/cudnn/mha_training_f32.cu \
    cuda/kernels/cudnn/mha_training_f32.ptx \
    cuda/kernels/cudnn/mha_training_f32.sm_86.cubin \
    cuda/kernels/cudnn/mha_training_f32_abi.h \
    cuda/kernels/cudnn/build_mha_training_f32_ptx.sh \
    cuda/kernels/cudnn/build_mha_training_f32_cubin.sh \
    tests/cudnn_mha_training_f32_gpu_regression.c \
    tests/cudnn_mha_training_f32_oracle.c \
    tests/cudnn_mha_training_f32_oracle.h \
    tests/cudnn_mha_training_f32_oracle_test.c \
    tests/run_cudnn_mha_training_f32_gpu_regression.sh \
    tests/cudnn_b2b_causal_conv1d_gpu.c \
    tests/cudnn_fft_causal_conv1d_gpu.c \
    tests/cudnn_fft_causal_conv1d_official_abi.c \
    tests/cudnn_fft_causal_conv1d_cpu_oracle.c \
    tests/run_cudnn_fft_causal_conv1d_gpu.sh \
    tests/cudnn_fft_causal_conv1d_backward_gpu.c \
    tests/cudnn_longfft_causal_conv1d_size_query.c \
    tests/cudnn_longfft_causal_conv1d_gpu.c \
    tests/cudnn_longfft_causal_conv1d_official_abi.c \
    tests/cudnn_long_fft_causal_conv1d_cpu_oracle.c \
    tests/compile_cudnn_longfft_causal_conv1d_official_abi.sh \
    tests/run_cudnn_long_fft_causal_conv1d_cpu_oracle.sh \
    tests/cudnn_fft_causal_conv1d_backward_official_abi.c \
    tests/cudnn_fft_causal_conv1d_backward_cpu_oracle.c \
    tests/cudnn_legacy_fusedops_bn_finalize_gpu.c \
    tests/cudnn_legacy_fusedops_official_abi.c \
    tests/cudnn_legacy_fusedops_bn_finalize_oracle.c \
    tests/run_cudnn_fft_causal_conv1d_backward_gpu.sh \
    tests/run_cudnn_fft_causal_conv1d_backward_cpu_oracle.sh \
    tests/compile_cudnn_legacy_fusedops_official_abi.sh \
    tests/run_cudnn_legacy_fusedops_bn_finalize_gpu.sh \
    tests/run_cudnn_legacy_fusedops_bn_finalize_oracle.sh \
    tests/run_cudnn_legacy_fusedops_static_fixtures.sh \
    tests/cudnn_b2b_causal_conv1d_official_abi.c \
    tests/cudnn_b2b_causal_conv1d_cpu_oracle.c \
    tests/run_cudnn_b2b_causal_conv1d_gpu.sh \
    tests/cudnn_rnn_tanh_f32_cuda.c \
    tests/cudnn_rnn_tanh_f32_official_abi.c \
    tests/cudnn_rnn_tanh_f32_oracle.c \
    tests/cudnn_rnn_tanh_f32_oracle.h \
    tests/cudnn_rnn_tanh_f32_oracle_test.c \
    tests/cudnn_rnn_tanh_f32_test_data.h \
    tests/cudnn_rnn_tanh_training_f32_cuda.c \
    tests/cudnn_rnn_dynamic_f32_cuda.c \
    tests/cudnn_rnn_dynamic_f32_official_abi.c \
    cuda/cudnn_b2b_causal_conv1d_fwd.c \
    cuda/cudnn_fft_causal_conv1d_fwd.c \
    cuda/cudnn_fft_causal_conv1d_bwd.c \
    cuda/cudnn_longfft_causal_conv1d.c \
    cuda/cudnn_rnn_tanh_training_internal.h \
    cuda/cudnn_legacy_fusedops.c \
    cuda/kernels/cudnn/b2b_causal_conv1d_f32.cu \
    cuda/kernels/cudnn/b2b_causal_conv1d_f32_abi.h \
    cuda/kernels/cudnn/b2b_causal_conv1d_f32.ptx \
    cuda/kernels/cudnn/b2b_causal_conv1d_f32.sm_86.cubin \
    cuda/kernels/cudnn/fft_causal_conv1d_f32.cu \
    cuda/kernels/cudnn/fft_causal_conv1d_f32_abi.h \
    cuda/kernels/cudnn/fft_causal_conv1d_f32.ptx \
    cuda/kernels/cudnn/fft_causal_conv1d_f32.sm_86.cubin \
    cuda/kernels/cudnn/build_fft_causal_conv1d_f32_ptx.sh \
    cuda/kernels/cudnn/build_fft_causal_conv1d_f32_cubin.sh \
    cuda/kernels/cudnn/verify_fft_causal_conv1d_f32_cubin.py \
    cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.cu \
    cuda/kernels/cudnn/fft_causal_conv1d_backward_f32_abi.h \
    cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.ptx \
    cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.sm_86.cubin \
    cuda/kernels/cudnn/longfft_causal_conv1d_f32.cu \
    cuda/kernels/cudnn/longfft_causal_conv1d_f32_abi.h \
    cuda/kernels/cudnn/longfft_causal_conv1d_f32.ptx \
    cuda/kernels/cudnn/longfft_causal_conv1d_f32.sm_86.cubin \
    cuda/kernels/cudnn/build_longfft_causal_conv1d_f32_ptx.sh \
    cuda/kernels/cudnn/build_longfft_causal_conv1d_f32_cubin.sh \
    cuda/kernels/cudnn/verify_longfft_causal_conv1d_f32_cubin.py \
    cuda/kernels/cudnn/bn_finalize_f32.cu \
    cuda/kernels/cudnn/bn_finalize_f32_abi.h \
    cuda/kernels/cudnn/bn_finalize_f32.ptx \
    cuda/kernels/cudnn/bn_finalize_f32.sm_86.cubin \
    cuda/kernels/cudnn/build_fft_causal_conv1d_backward_f32_ptx.sh \
    cuda/kernels/cudnn/build_fft_causal_conv1d_backward_f32_cubin.sh \
    cuda/kernels/cudnn/build_bn_finalize_f32_ptx.sh \
    cuda/kernels/cudnn/build_bn_finalize_f32_cubin.sh \
    cuda/kernels/cudnn/verify_fft_causal_conv1d_backward_f32_cubin.py \
    cuda/kernels/cudnn/verify_bn_finalize_f32.sh \
    cuda/kernels/cudnn/build_b2b_causal_conv1d_f32_ptx.sh \
    cuda/kernels/cudnn/build_b2b_causal_conv1d_f32_cubin.sh \
    cuda/kernels/cudnn/verify_b2b_causal_conv1d_f32_cubin.py \
    cuda/kernels/cudnn/rnn_tanh_f32.cu \
    cuda/kernels/cudnn/rnn_tanh_f32_abi.h \
    cuda/kernels/cudnn/rnn_tanh_f32.ptx \
    cuda/kernels/cudnn/rnn_tanh_f32.sm_86.cubin \
    cuda/kernels/cudnn/build_rnn_tanh_f32_ptx.sh \
    cuda/kernels/cudnn/build_rnn_tanh_f32_cubin.sh \
    cuda/kernels/cudnn/rnn_tanh_training_f32_abi.h \
    cuda/kernels/cudnn/rnn_dynamic_tanh_f32_abi.h \
    cuda/kernels/cudnn/verify_rnn_tanh_f32_cubin.py \
    cuda/kernels/cudnn/multihead_attn_f32.cu \
    cuda/kernels/cudnn/multihead_attn_f32_abi.h \
    cuda/kernels/cudnn/multihead_attn_f32.ptx \
    cuda/kernels/cudnn/multihead_attn_f32.sm_86.cubin \
    cuda/kernels/cudnn/build_multihead_attn_f32_ptx.sh \
    cuda/kernels/cudnn/build_multihead_attn_f32_cubin.sh \
    tests/cudnn_gnn_agg_maxmin_cuda.c \
    include/cudnn_gnn_ops.h \
    cuda/kernels/cudnn/gnn_agg_simple_f32.sm_86.cubin \
    cuda/kernels/cudnn/gnn_mha_gat_f32.sm_86.cubin \
    tests/cudnn_ctc_gpu_regression.c \
    tests/cudnn_causal_conv1d_gpu_regression.c \
    tests/cudnn_causal_conv1d_nwh_gpu_regression.c \
    cuda/kernels/cudnn/causal_conv1d_nwh_f32.sm_86.cubin \
    include/cudnn_subquadratic_ops.h \
    include/cudnn_fft_causal_conv1d.h \
    include/cudnn_fft_causal_conv1d_backward.h \
    include/cudnn_longfft_causal_conv1d.h \
    cuda/kernels/cudnn/causal_conv1d_f32.sm_86.cubin \
    cuda/kernels/cudnn/ctc_f32.sm_86.cubin \
    cuda/kernels/cudnn/spatial_transformer_f32.sm_86.cubin \
    tests/cudnn_seq_data.c \
    tests/cudnn_error_callback.c \
    tests/cudnn_transform_tensor.c \
    tests/cudnn_transform_tensor_ex.c \
    tests/cudnn_derive_filter_regression.c \
    tests/cudnn_conv2d_backward_fft_gpu.c \
    tests/probes/cudnn_folded_conv_backward_data_probe.c \
    tests/probes/cudnn_folded_conv_backward_data_official_abi.c \
    tests/probes/cudnn_backward_data_polyphase_cpu_oracle.c \
    tests/probes/cudnn_backward_data_polyphase_cpu_oracle.py \
    tests/cudnn_im2col.c \
    tests/cudnn_normalization.c \
    tests/cudnn_lrn_reference.c \
    cuda/cudnn_divisive_normalization.c \
    cuda/kernels/cudnn/divnorm_f32.cu \
    cuda/kernels/cudnn/divnorm_f32_abi.h \
    cuda/kernels/cudnn/divnorm_f32.ptx \
    cuda/kernels/cudnn/divnorm_f32.sm_86.cubin \
    cuda/kernels/cudnn/build_divnorm_f32_ptx.sh \
    cuda/kernels/cudnn/build_divnorm_f32_cubin.sh \
    cuda/kernels/cudnn/verify_divnorm_f32.sh \
    tests/cudnn_divnorm_cpu_oracle.c \
    tests/cudnn_divnorm_gpu.c \
    tests/check-cudnn-divnorm-gpu.py \
    tests/cudnn_divnorm_official_abi.c \
    tests/compile_cudnn_divnorm_official_abi.sh \
    tests/audit-cudnn-exports.py \
    tests/cudnn_reduce.c \
    tests/cudnn_reduce_half_float.c \
    cuda/cudnn_reduce_internal.h \
    tests/cudnn_dropout.c \
    tests/cudnn_convolution_bias_activation.c \
    cuda/kernels/cudnn/transform_tensor_f32.sm_86.cubin \
    cuda/kernels/cudnn/im2col_f32.sm_86.cubin \
    cuda/kernels/cudnn/lrn_f32.sm_86.cubin \
    cuda/kernels/cudnn/reduce_f32.sm_86.cubin \
    cuda/kernels/cudnn/dropout_f32.sm_86.cubin \
    cuda/cudnn_pooling.c \
    cuda/cudnn_pooling_internal.h \
    tests/cudnn_batchnorm.c \
    tests/cudnn_batchnorm_ex.c \
    tests/cudnn_batchnorm_training_mixed_gpu.c \
    tests/cudnn_batchnorm_inference_mixed_gpu.c \
    tests/cudnn_batchnorm_inference_mixed_oracle.h \
    tests/cudnn_batchnorm_inference_mixed_oracle_test.c \
    tests/cudnn_batchnorm_inference_official_abi.c \
    tests/run_cudnn_batchnorm_inference_static_fixtures.sh \
    cuda/kernels/cudnn/batchnorm_inference_f32.cu \
    cuda/kernels/cudnn/batchnorm_inference_f32.ptx \
    cuda/kernels/cudnn/batchnorm_inference_f32.sm_86.cubin \
    cuda/kernels/cudnn/batchnorm_inference_f32_abi.h \
    cuda/kernels/cudnn/batchnorm_training_f32.cu \
    cuda/kernels/cudnn/batchnorm_training_f32.ptx \
    cuda/kernels/cudnn/batchnorm_training_f32.sm_86.cubin \
    cuda/kernels/cudnn/batchnorm_training_f32_abi.h \
    cuda/kernels/cudnn/batchnorm_graph_f32.cu \
    cuda/kernels/cudnn/batchnorm_graph_f32.ptx \
    cuda/kernels/cudnn/batchnorm_graph_f32.sm_86.cubin \
    cuda/kernels/cudnn/batchnorm_graph_f32_abi.h \
    cuda/kernels/cudnn/rebuild-batchnorm-inference.sh \
    cuda/kernels/cudnn/norm_forward.cu \
    cuda/kernels/cudnn/norm_forward.ptx \
    cuda/kernels/cudnn/norm_forward.sm_86.cubin \
    cuda/kernels/cudnn/norm_forward_abi.h \
    cuda/kernels/cudnn/rebuild-norm-forward.sh \
    cuda/kernels/cudnn/norm_backward.cu \
    cuda/kernels/cudnn/norm_backward.ptx \
    cuda/kernels/cudnn/norm_backward.sm_86.cubin \
    cuda/kernels/cudnn/norm_backward_abi.h \
    bin/fft_double \
    bin/fft_plan_many \
    bin/fft_xt_workarea \
    bin/cufft_library_metadata \
    bin/cufft_plan_many64_abi \
    bin/cufft_plan_many64_gpu \
    bin/cufft_rank3_cpu \
    bin/cufft_plan3d_abi \
    bin/cufft_plan3d_c2c_gpu \
    bin/cufft_plan3d_z2z_gpu \
    bin/cufft_plan3d_real_gpu \
    bin/cufft_rank3_real_cpu \
    bin/cufft_plan3d_real64_gpu \
    bin/cufft_plan3d_padded_gpu \
    bin/cufft_embedded_complex_gpu \
    bin/cufft_rank3_real64_cpu \
    bin/cufft_estimate_cpu \
    tests/fft_double.c \
    tests/fft_plan_many.c \
    tests/fft_xt_workarea.c \
    tests/cufft_library_metadata.c \
    cuda/cufft_rank3_internal.c \
    cuda/cufft_rank3_internal.h \
    cuda/cufft_estimate_internal.c \
    cuda/cufft_estimate_internal.h \
    tests/cufft_rank3_cpu.c \
    tests/cufft_estimate_cpu.c \
    tests/cufft_plan3d_abi.c \
    tests/cufft_plan3d_c2c_gpu.c \
    tests/cufft_plan3d_z2z_gpu.c \
    tests/cufft_plan3d_real_gpu.c \
    tests/cufft_rank3_real_cpu.c \
    tests/cufft_plan3d_real64_gpu.c \
    tests/cufft_plan3d_padded_gpu.c \
    tests/cufft_embedded_complex_gpu.c \
    tests/cufft_rank3_real64_cpu.c \
    tests/cufft_rank3_real64_abi.c \
    tests/cufft_plan_many64_abi.c \
    tests/cufft_plan_many64_gpu.c \
    include/cufftXt.h \
    cuda/kernels/cufft/fft64_abi.h \
    cuda/kernels/cufft/fft_embedded_abi.h \
    bin/cudnn_op_tensor \
    bin/cudnn_tensor_utilities \
    tests/cudnn_op_tensor.c \
    tests/cudnn_tensor_utilities.c \
    cuda/kernels/cudnn/op_tensor_f32.cu \
    cuda/kernels/cudnn/op_tensor_f32.ptx \
    cuda/kernels/cudnn/op_tensor_f32.sm_86.cubin \
    cuda/kernels/cudnn/op_tensor_f32_abi.h \
    cuda/kernels/cudnn/tensor_fill_f32_abi.h \
    cuda/kernels/cudnn/tensor_update_f32_abi.h \
    cuda/kernels/cudnn/build_op_tensor_ptx.sh \
    cuda/kernels/cudnn/build_op_tensor_cubin.sh \
    cuda/kernels/cudnn/sdpa_forward.cu \
    cuda/kernels/cudnn/sdpa_forward.ptx \
    cuda/kernels/cudnn/sdpa_forward.sm_86.cubin \
    cuda/kernels/cudnn/sdpa_forward_abi.h \
    cuda/kernels/cudnn/rebuild-sdpa-forward.sh \
    cuda/kernels/philox4x32.h \
    cuda/kernels/cudnn/sdpa_device.h \
    cuda/kernels/cudnn/sdpa_backward.cu \
    cuda/kernels/cudnn/sdpa_backward.ptx \
    cuda/kernels/cudnn/sdpa_backward.sm_86.cubin \
    cuda/kernels/cudnn/sdpa_backward_abi.h \
    cuda/kernels/cudnn/rebuild-sdpa-backward.sh \
    cuda/kernels/cudnn/rebuild-norm-backward.sh \
    tests/cudnn_pooling.c \
    cuda/cudnn_api.c \
    tests/pytorch-aten/README.md \
    tests/pytorch-aten/device_image_probe.c \
    tests/pytorch-aten/hardshrink_smoke.cpp \
    tests/pytorch-aten/hardshrink_backward_smoke.cpp \
    tests/pytorch-aten/select-generated-ops.py \
    tests/pytorch-aten/build-kernel.sh \
    tests/pytorch-aten/build-host-slice.sh \
    tests/pytorch-aten/build-jiterator.sh \
    tests/pytorch-aten/jiterator_smoke.cpp \
    tests/pytorch-toolchain/README.md \
    tests/pytorch-toolchain/CMakeLists.txt \
    tests/pytorch-toolchain/run-probe.sh \
    tests/pytorch-toolchain/link_probe.cpp \
    tests/pytorch-toolchain/vector_add.cu \
    tests/pytorch-toolchain/stage-toolkit.py \
    tests/pytorch-toolchain/nvk-cuda-toolkit.cmake \
    tests/pytorch-toolchain/nvk-clang-cuda-rules.cmake \
    tests/pytorch-toolchain/pytorch_python_smoke.py \
    tests/pytorch-toolchain/pytorch_batchnorm_training.py \
    tests/pytorch-toolchain/cmake-4.5.1-darwin-cuda.patch \
    tests/pytorch-toolchain/pytorch-v2.8.0-darwin-cuda.patch \
    tests/pytorch-toolchain/pytorch_tensorbase_abi_probe.cu \
    tests/pytorch-toolchain/cutlass-ad7b2f5-darwin-libcxx.patch \
    tests/pytorch-toolchain/pytorch-v2.8.0-nvk-sm86-only.patch \
    tests/pytorch-toolchain/pytorch-v2.8.0-nvk-bf16-batchnorm.patch \
    tests/pytorch-aten/lazy-nvrtc-darwin.patch \
    tests/pytorch-aten/verify-jiterator.py \
    tests/cudnn_frontend.cpp \
    tests/cudnn_norm_frontend.cpp \
    tests/cudnn_norm_backward_frontend.cpp \
    tests/cudnn_test_float16.h \
    tests/numba_cuda.py \
    cuda/kernels/cudnn/pointwise_f32.sm_86.cubin \
    cuda/kernels/cudnn/pointwise_abi.h \
    cuda/kernels/cudnn/pooling_f32_abi.h \
    cuda/kernels/cudnn/conv2d_device.h \
    cuda/kernels/cudnn/conv3d_abi.h \
    cuda/kernels/cudnn/conv3d.cu \
    cuda/kernels/cudnn/conv3d.ptx \
    cuda/kernels/cudnn/conv3d.sm_86.cubin \
    cuda/kernels/cudnn/conv_bias_abi.h \
    cuda/kernels/cudnn/conv_bias.cu \
    cuda/kernels/cudnn/conv_bias.ptx \
    cuda/kernels/cudnn/conv_bias.sm_86.cubin \
    cuda/kernels/cudnn/pooling_f32.cu \
    cuda/kernels/cudnn/pooling_f32.ptx \
    cuda/kernels/cudnn/pooling_f32.sm_86.cubin \
    cuda/kernels/cudnn/resample_f32.ptx \
    cuda/kernels/cudnn/resample_f32.sm_86.cubin \
    cuda/kernels/cudnn/resample3d_f32.ptx \
    cuda/kernels/cudnn/resample3d_f32.sm_86.cubin \
    cuda/kernels/cudnn/rebuild-pooling-f32.sh \
    bin/clang_host_vector_add \
    bin/runtime_launch_config \
    bin/legacy_argument_sizes \
    bin/device_flags \
    bin/device_va_guard \
    bin/device_max_allocation_size \
    bin/device_reset \
    tests/device_reset.c \
    bin/runtime_capabilities \
    bin/occupancy \
    bin/host_register \
    tests/runtime_launch_config.c \
    tests/legacy_argument_sizes.cu \
    cuda/kernels/legacy_argument_sizes.ptx \
    cuda/kernels/legacy_argument_sizes.sm_86.cubin \
    cuda/kernels/legacy_argument_sizes.sm_86.nvfatbin \
    cuda/kernels/rebuild-legacy-argument-sizes.sh \
    tests/device_flags.c \
    tests/device_max_allocation_size.c \
    tests/runtime_capabilities.c \
    tests/occupancy.cpp \
    tests/occupancy_kernel.cu \
    cuda/runtime_occupancy.c \
    tests/host_register.c \
    cuda/runtime_api.c \
    cuda/runtime_host_register.c \
    cuda/runtime_memory_pool.c \
    cuda/runtime_internal.h \
    bin/make_nvfatbin \
    bin/make_module_fatbin \
    bin/module_fatbin_gpu \
    tests/make_module_fatbin.c \
    tests/module_fatbin_gpu.c \
    bin/cuda_jit_flags_gpu \
    tests/cuda_jit_flags_gpu.c \
    bin/driver_link_max_registers_gpu \
    tests/driver_link_max_registers_gpu.c \
    licenses/zstd/LICENSE \
    tests/clang_host_stub.cu \
    tests/clang_host_compat.h \
    tests/cudnn_backward.c \
    cuda/kernels/vector_add.clang.ptx \
    cuda/kernels/vector_add.sm_86.nvfatbin \
    cuda/kernels/build-cu-app.sh \
    cuda/kernels/rebuild-fixture-nvjitlink.sh \
    cuda/kernels/ptxjit.c \
    cuda/cubin_elf.h \
    cuda/device_target.h \
    dlss/elfhost.c \
    dlss/elfhost.h \
    dlss/lnxlibc.c \
    dlss/lnxlibc.h \
    cuda/kernels/cudnn/conv2d_backward_f32.cu \
    cuda/kernels/cudnn/conv2d_backward_f32.ptx \
    cuda/kernels/cudnn/conv2d_backward_f32.sm_86.cubin \
    cuda/kernels/cudnn/conv2d_backward_fft_f32.cu \
    cuda/kernels/cudnn/conv2d_backward_fft_f32_abi.h \
    cuda/kernels/cudnn/conv2d_backward_fft_f32.ptx \
    cuda/kernels/cudnn/conv2d_backward_fft_f32.sm_86.cubin \
    cuda/kernels/cudnn/rebuild-conv2d-backward-fft-f32.sh \
    cuda/kernels/cudnn/softmax_f32.cu \
    cuda/kernels/cudnn/softmax_f32.ptx \
    cuda/kernels/cudnn/softmax_f32.sm_86.cubin \
    cuda/kernels/cudnn/softmax_f32_abi.h \
    cuda/kernels/cudnn/build_softmax_ptx.sh \
    cuda/kernels/cudnn/build_softmax_cubin.sh \
    cuda/kernels/cudnn/activation_f32.cu \
    cuda/kernels/cudnn/activation_f32.ptx \
    cuda/kernels/cudnn/activation_f32.sm_86.cubin \
    cuda/kernels/cudnn/activation_f32_abi.h \
    cuda/kernels/cudnn/build_activation_ptx.sh \
    cuda/kernels/cudnn/build_activation_cubin.sh; do
    if ! grep -Fqx "$package_name/$relative_file" "$stage/archive-files.txt"; then
        fail "archive is missing required SDK input: $relative_file"
    fi
done

if [[ -n $RENDERER_BUILD_DIR ]]; then
    for relative_file in \
        renderer/libvulkan_nouveau.dylib \
        renderer/PROVENANCE.txt \
        renderer/DEPENDENCIES.txt \
        renderer/BUILD.txt \
        renderer/exports.txt \
        renderer/source-inputs.txt \
        renderer/tests/GPU-TESTS.txt \
        renderer/tests/virtual52-sm86.cubin \
        renderer/licenses/Mesa-license.rst \
        renderer/licenses/NullMoth-LICENSE-PolyForm-Noncommercial-1.0.0.txt \
        renderer/licenses/nvk-rust-crates.txt \
        renderer/source/build/build_nvk.sh \
        renderer/source/nvk/MESA_BASE; do
        if ! grep -Fqx "$package_name/$relative_file" "$stage/archive-files.txt"; then
            fail "self-built renderer archive is missing required provenance: $relative_file"
        fi
    done
fi

shasum -a 256 "$temporary_archive" | sed "s|$temporary_archive|$archive_name|" > "$temporary_checksum"
mv "$temporary_archive" "$archive_path"
published_archive=$archive_path
mv "$temporary_checksum" "$checksum_path"
published_archive=

printf 'Created %s\n' "$archive_path"
printf 'SHA-256 %s\n' "$(awk '{print $1}' "$checksum_path")"
