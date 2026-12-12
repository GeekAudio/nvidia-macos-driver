CC = clang
CXX = clang++
CFLAGS ?= -O2 -g
VULKAN_HEADERS ?= $(HOME)/Vulkan-Headers/include
OUT ?= build
# Use a separate output directory for architecture-specific builds.
KERNEL_SM ?= 86
ifneq ($(words $(KERNEL_SM)),1)
$(error KERNEL_SM must be 86, 89 or 120)
endif
ifneq ($(filter 86 89 120,$(KERNEL_SM)),$(KERNEL_SM))
$(error KERNEL_SM must be 86, 89 or 120)
endif
CPPFLAGS += -DNVK_CUDA_BUNDLED_SM=$(KERNEL_SM)
NUMBA_CUDA_INCLUDE_PATH ?= $(abspath include)
NVK_CUDA_NVJITLINK ?= $(HOME)/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12
LIB = $(OUT)/libcuda_nvk.dylib
RUNTIME = $(OUT)/libcudart_nvk.dylib
BLAS = $(OUT)/libcublas_nvk.dylib
BLASLT = $(OUT)/libcublasLt_nvk.dylib
DNN = $(OUT)/libcudnn_nvk.dylib
FFT = $(OUT)/libcufft_nvk.dylib
CURAND = $(OUT)/libcurand_nvk.dylib
CURAND_KERNEL = kernels/curand/curand_philox.sm_86.cubin
SPARSE = $(OUT)/libcusparse_nvk.dylib
SPGEMM_KERNEL = kernels/cusparse/spgemm.sm_86.cubin
SPSV_KERNEL = kernels/cusparse/spsv.sm_86.cubin
SPARSE_LEGACY_KERNEL = kernels/cusparse/legacy.sm_86.cubin
SPARSE_SDDMM_KERNEL = kernels/cusparse/sddmm.sm_86.cubin
SPARSE_SORT_KERNEL = kernels/cusparse/legacy_sort.sm_86.cubin
SPARSE_BSRSV2_KERNEL = kernels/cusparse/bsrsv2.sm_86.cubin
SPARSE_BSRSV2_COMPLEX_KERNEL = kernels/cusparse/bsrsv2_complex.sm_86.cubin
SPARSE_BSRSM2_KERNEL = kernels/cusparse/bsrsm2.sm_86.cubin
SPMV_COO_KERNEL = kernels/cusparse/spmv_coo.sm_86.cubin
SPMM_COO_KERNEL = kernels/cusparse/spmm_coo.sm_86.cubin
SOLVER = $(OUT)/libcusolver_nvk.dylib
SOLVER_KERNEL = kernels/cusolver/cholesky.sm_86.cubin
SOLVER_COMPLEX_KERNEL = kernels/cusolver/complex_cholesky.sm_86.cubin
SOLVER_POTRI_KERNEL = kernels/cusolver/potri.sm_86.cubin
SOLVER_LU_KERNEL = kernels/cusolver/lu.sm_86.cubin
SOLVER_ORMQR_KERNEL = kernels/cusolver/ormqr.sm_86.cubin
SOLVER_ORGQR_KERNEL = kernels/cusolver/orgqr.sm_86.cubin
SOLVER_QR_KERNEL = kernels/cusolver/geqrf.sm_86.cubin
SOLVER_COMPLEX_QR_KERNEL = kernels/cusolver/complex_geqrf.sm_86.cubin
SOLVER_COMPLEX_UNGQR_KERNEL = kernels/cusolver/complex_ungqr.sm_86.cubin
SOLVER_COMPLEX_UNMQR_KERNEL = kernels/cusolver/complex_unmqr.sm_86.cubin
SOLVER_EIGEN_KERNEL = kernels/cusolver/eigen.sm_86.cubin
SOLVER_GESVD_KERNEL = kernels/cusolver/gesvd.sm_86.cubin
SOLVER_COMPLEX_GESVD_KERNEL = kernels/cusolver/complex_gesvd.sm_86.cubin
SOLVER_GESVDA_KERNEL = kernels/cusolver/gesvda.sm_86.cubin
SOLVER_SYTRS_KERNEL = kernels/cusolver/sytrs.sm_86.cubin
SOLVER_SYTRF_KERNEL = kernels/cusolver/sytrf.sm_86.cubin
SOLVER_GESVDJ_KERNEL = kernels/cusolver/gesvdj.sm_86.cubin
NVVM = $(OUT)/libnvvm_nvk.dylib
NVVM_HEADERS = nvvm_compile_internal.h nvvm_wire.h include/nvvm.h
NVRTC = $(OUT)/libnvrtc_nvk.dylib
NVRTC_HEADERS = nvrtc_compile_internal.h nvrtc_wire.h include/nvrtc.h
NVRTC_WORKER = $(OUT)/nvrtc_compile
NVJITLINK = $(OUT)/libnvJitLink_nvk.dylib
NVJITLINK_HEADERS = nvjitlink_internal.h nvjitlink_wire.h include/nvJitLink.h
NVJITLINK_WORKER = $(OUT)/nvjitlink_worker
NVRTC_LTO_EMIT_DIR ?=
NVJITLINK_LTO_DIR ?=
OFFICIAL_CUDA_12_9_INCLUDE ?=
OFFICIAL_CUDA_12_9_NVCC_INCLUDE ?=
OFFICIAL_CUDA_12_9_CCCL_INCLUDE ?=
VECTOR = $(OUT)/vector_add
GEMM = $(OUT)/matmul
CLANG_HOST_STUB = $(OUT)/clang_host_stub.o
CLANG_HOST_TEST = $(OUT)/clang_host_vector_add
KERNEL = kernels/vector_add.sm_86.cubin
CLANG_HOST_FATBIN = kernels/vector_add.sm_86.nvfatbin
BLAS_KERNEL = kernels/macuda/gemm.sm_86.cubin
BLASLT_KERNEL = kernels/cublaslt/gemm.sm_86.cubin
BLAS_BATCHED_KERNEL = kernels/cublaslt/gemm_batched_ptrarray.sm_86.cubin
BLAS_REDUCTIONS_DOUBLE_KERNEL = kernels/cublas/reductions_double.sm_86.cubin
BLAS_REDUCTIONS_COMPLEX_KERNEL = kernels/cublas/reductions_complex.sm_86.cubin
BLAS_REDUCTIONS_KERNEL = kernels/cublas/reductions.sm_86.cubin
BLAS_VECTORS_DOUBLE_KERNEL = kernels/cublas/vectors_double.sm_86.cubin
BLAS_VECTORS_KERNEL = kernels/cublas/vectors.sm_86.cubin
BLAS_STRSM_BATCHED_KERNEL = kernels/cublas/strsm_batched.sm_86.cubin
BLAS_GEQRF_BATCHED_KERNEL = kernels/cublas/geqrf_batched.sm_86.cubin
BLAS_GELS_BATCHED_KERNEL = kernels/cublas/gels_batched.sm_86.cubin
BLAS_GEMM_DOUBLE_KERNEL = kernels/cublas/gemm_double.sm_86.cubin
BLAS_GEMM_COMPLEX_KERNEL = kernels/cublas/gemm_complex.sm_86.cubin
BLAS_GEMV_COMPLEX_KERNEL = kernels/cublas/gemv_complex.sm_86.cubin
DNN_KERNEL = kernels/cudnn/conv2d_f32.sm_86.cubin
DNN_BACKWARD_KERNEL = kernels/cudnn/conv2d_backward_f32.sm_86.cubin
DNN_BACKWARD_FFT_KERNEL = kernels/cudnn/conv2d_backward_fft_f32.sm_86.cubin
DNN_CONV3D_KERNEL = kernels/cudnn/conv3d.sm_86.cubin
DNN_BIAS_KERNEL = kernels/cudnn/conv_bias.sm_86.cubin
DNN_POINTWISE_KERNEL = kernels/cudnn/pointwise_f32.sm_86.cubin
DNN_SOFTMAX_KERNEL = kernels/cudnn/softmax_f32.sm_86.cubin
DNN_ACTIVATION_KERNEL = kernels/cudnn/activation_f32.sm_86.cubin
DNN_BATCHNORM_KERNEL = kernels/cudnn/batchnorm_inference_f32.sm_86.cubin
DNN_BATCHNORM_GRAPH_KERNEL = kernels/cudnn/batchnorm_graph_f32.sm_86.cubin
DNN_BATCHNORM_TRAINING_KERNEL = kernels/cudnn/batchnorm_training_f32.sm_86.cubin
DNN_OP_TENSOR_KERNEL = kernels/cudnn/op_tensor_f32.sm_86.cubin
DNN_TRANSFORM_TENSOR_KERNEL = kernels/cudnn/transform_tensor_f32.sm_86.cubin
DNN_IM2COL_KERNEL = kernels/cudnn/im2col_f32.sm_86.cubin
DNN_SPATIAL_KERNEL = kernels/cudnn/spatial_transformer_f32.sm_86.cubin
DNN_GNN_AGG_KERNEL = kernels/cudnn/gnn_agg_simple_f32.sm_86.cubin
DNN_GNN_GAT_KERNEL = kernels/cudnn/gnn_mha_gat_f32.sm_86.cubin
DNN_GNN_GAT_BACKWARD_KERNEL = kernels/cudnn/gnn_mha_gat_backward_f32.sm_86.cubin
DNN_GNN_GAT_V2_KERNEL = kernels/cudnn/gnn_mha_gat_v2_f32.sm_86.cubin
DNN_GNN_GAT_V2_BACKWARD_KERNEL = kernels/cudnn/gnn_mha_gat_v2_backward_f32.sm_86.cubin
DNN_ATTN_KERNEL = kernels/cudnn/multihead_attn_f32.sm_86.cubin
DNN_ATTN_TRAINING_KERNEL = kernels/cudnn/mha_training_f32.sm_86.cubin
DNN_B2B_CAUSAL_KERNEL = kernels/cudnn/b2b_causal_conv1d_f32.sm_86.cubin
DNN_FFT_CAUSAL_KERNEL = kernels/cudnn/fft_causal_conv1d_f32.sm_86.cubin
DNN_FFT_CAUSAL_BWD_KERNEL = kernels/cudnn/fft_causal_conv1d_backward_f32.sm_86.cubin
DNN_LONGFFT_CAUSAL_KERNEL = kernels/cudnn/longfft_causal_conv1d_f32.sm_86.cubin
DNN_BN_FINALIZE_KERNEL = kernels/cudnn/bn_finalize_f32.sm_86.cubin
DNN_CTC_KERNEL = kernels/cudnn/ctc_f32.sm_86.cubin
DNN_RNN_LSTM_KERNEL = kernels/cudnn/rnn_lstm_f32.sm_86.cubin
DNN_RNN_TANH_KERNEL = kernels/cudnn/rnn_tanh_f32.sm_86.cubin
DNN_RNN_LSTM_BACKWARD_KERNEL = kernels/cudnn/rnn_lstm_backward_f32.sm_86.cubin
DNN_CAUSAL_CONV_KERNEL = kernels/cudnn/causal_conv1d_f32.sm_86.cubin
DNN_CAUSAL_CONV_NWH_KERNEL = kernels/cudnn/causal_conv1d_nwh_f32.sm_86.cubin
DNN_LRN_KERNEL = kernels/cudnn/lrn_f32.sm_86.cubin
DNN_DIVNORM_KERNEL = kernels/cudnn/divnorm_f32.sm_86.cubin
DNN_REDUCE_KERNEL = kernels/cudnn/reduce_f32.sm_86.cubin
DNN_DROPOUT_KERNEL = kernels/cudnn/dropout_f32.sm_86.cubin
DNN_SDPA_KERNEL = kernels/cudnn/sdpa_forward.sm_86.cubin
DNN_SDPA_BACKWARD_KERNEL = kernels/cudnn/sdpa_backward.sm_86.cubin
DNN_NORM_KERNEL = kernels/cudnn/norm_forward.sm_86.cubin
DNN_NORM_BACKWARD_KERNEL = kernels/cudnn/norm_backward.sm_86.cubin
DNN_POOLING_KERNEL = kernels/cudnn/pooling_f32.sm_86.cubin
DNN_RESAMPLE_KERNEL = kernels/cudnn/resample_f32.sm_86.cubin
DNN_RESAMPLE3D_KERNEL = kernels/cudnn/resample3d_f32.sm_86.cubin
DNN_SOURCES = cudnn_api.c cudnn_error.c cudnn_backend.c cudnn_graph_plan.c cudnn_graph_execute.c cudnn_pointwise.c cudnn_pooling.c
DNN_SOURCES += cudnn_lrn.c cudnn_divisive_normalization.c cudnn_reduce.c cudnn_dropout.c
DNN_SOURCES += cudnn_seq_data.c cudnn_transform_ex.c cudnn_im2col.c cudnn_normalization.c cudnn_rnn_descriptor.c
DNN_SOURCES += cudnn_spatial_transformer.c
DNN_SOURCES += cudnn_gnn_ops.c cudnn_gnn_mha_gat.c cudnn_gnn_mha_gat_v2.c cudnn_ctc.c
DNN_SOURCES += cudnn_gnn_mha_gat_backward.c
DNN_SOURCES += cudnn_gnn_mha_gat_v2_backward.c
DNN_SOURCES += cudnn_attn.c cudnn_attn_training.c
DNN_SOURCES += cudnn_rnn_execute.c cudnn_rnn_backward_execute.c
DNN_SOURCES += cudnn_subquadratic_ops.c cudnn_b2b_causal_conv1d_fwd.c
DNN_SOURCES += cudnn_fft_causal_conv1d_fwd.c
DNN_SOURCES += cudnn_fft_causal_conv1d_bwd.c cudnn_legacy_fusedops.c
DNN_SOURCES += cudnn_longfft_causal_conv1d.c
DNN_SOURCES += cudnn_shape_override_bridge.cpp
DNN_C_SOURCES = $(filter %.c,$(DNN_SOURCES))
DNN_CPP_SOURCES = $(filter %.cpp,$(DNN_SOURCES))
DNN_OBJECTS = $(addprefix $(OUT)/,$(patsubst %.c,%.o,$(DNN_C_SOURCES)) $(patsubst %.cpp,%.o,$(DNN_CPP_SOURCES)))
DNN_HEADERS = include/cudnn.h include/cudnn_backend.h include/cudnn_graph.h include/cublas_v2.h include/library_types.h cudnn_backend_internal.h cudnn_error_internal.h cudnn_graph_plan.h cudnn_reduce_internal.h cudnn_matmul_internal.h cudnn_pointwise_internal.h cudnn_pooling_internal.h kernels/cudnn/pointwise_abi.h kernels/cudnn/batchnorm_inference_f32_abi.h kernels/cudnn/batchnorm_inference_rank5_abi.h kernels/cudnn/batchnorm_training_f32_abi.h kernels/cudnn/batchnorm_graph_f32_abi.h kernels/cudnn/norm_forward_abi.h kernels/cudnn/tensor_fill_f32_abi.h kernels/cudnn/tensor_update_f32_abi.h kernels/cudnn/op_tensor_f32_abi.h kernels/cudnn/sdpa_forward_abi.h kernels/cudnn/sdpa_backward_abi.h kernels/cudnn/norm_backward_abi.h kernels/cudnn/activation_f32_abi.h kernels/cudnn/activation_rank5_abi.h kernels/cudnn/pooling_f32_abi.h
DNN_HEADERS += kernels/cudnn/transform_tensor_abi.h kernels/cudnn/transform_tensor_rank5_abi.h kernels/cudnn/lrn_f32_abi.h kernels/cudnn/divnorm_f32_abi.h kernels/cudnn/reduce_f32_abi.h
DNN_HEADERS += kernels/cudnn/conv2d_backward_fft_f32_abi.h
DNN_HEADERS += kernels/cudnn/dropout_f32_abi.h kernels/cudnn/im2col_f32_abi.h
DNN_HEADERS += kernels/cudnn/spatial_transformer_f32_abi.h
DNN_HEADERS += include/cudnn_gnn_ops.h kernels/cudnn/gnn_agg_simple_abi.h
DNN_HEADERS += include/cudnn_gnn_mha_gat.h kernels/cudnn/gnn_mha_gat_f32_abi.h
DNN_HEADERS += include/cudnn_gnn_mha_gat_backward.h kernels/cudnn/gnn_mha_gat_backward_f32_abi.h
DNN_HEADERS += include/cudnn_gnn_mha_gat_v2.h kernels/cudnn/gnn_mha_gat_v2_f32_abi.h
DNN_HEADERS += include/cudnn_attn.h kernels/cudnn/multihead_attn_f32_abi.h
DNN_HEADERS += cudnn_attn_training_internal.h kernels/cudnn/mha_training_f32_abi.h
DNN_HEADERS += include/cudnn_subquadratic_ops.h kernels/cudnn/b2b_causal_conv1d_f32_abi.h
DNN_HEADERS += include/cudnn_fft_causal_conv1d.h kernels/cudnn/fft_causal_conv1d_f32_abi.h
DNN_HEADERS += include/cudnn_fft_causal_conv1d_backward.h kernels/cudnn/fft_causal_conv1d_backward_f32_abi.h
DNN_HEADERS += include/cudnn_longfft_causal_conv1d.h kernels/cudnn/longfft_causal_conv1d_f32_abi.h
DNN_HEADERS += kernels/cudnn/bn_finalize_f32_abi.h
DNN_HEADERS += include/cudnn_gnn_mha_gat_v2_backward.h kernels/cudnn/gnn_mha_gat_v2_backward_f32_abi.h
DNN_HEADERS += kernels/cudnn/ctc_f32_abi.h
DNN_HEADERS += kernels/cudnn/rnn_lstm_f32_abi.h
DNN_HEADERS += kernels/cudnn/rnn_tanh_f32_abi.h
DNN_HEADERS += include/nvrtc.h kernels/cudnn/rnn_dynamic_tanh_f32_abi.h
DNN_HEADERS += cudnn_rnn_tanh_training_internal.h kernels/cudnn/rnn_tanh_training_f32_abi.h
DNN_HEADERS += include/cuda_runtime_api.h cuda_subset.h kernels/cudnn/conv2d_f32_abi.h
DNN_HEADERS += kernels/cudnn/conv3d_abi.h kernels/cudnn/conv_bias_abi.h kernels/cudnn/softmax_f32_abi.h
DNN_HEADERS += kernels/cudnn/rnn_lstm_training_f32_abi.h kernels/cudnn/rnn_lstm_backward_f32_abi.h
DNN_HEADERS += cudnn_reorder_internal.h
DNN_HEADERS += include/cudnn_subquadratic_ops.h kernels/cudnn/causal_conv1d_f32_abi.h
DNN_HEADERS += cudnn_api_lock.h
DNN_LEGACY_TESTS = $(addprefix $(OUT)/,cudnn_metadata cudnn_transform_tensor cudnn_transform_tensor_ex cudnn_lrn_reference cudnn_reduce cudnn_reduce_half_float cudnn_convolution_bias_activation cudnn_dropout cudnn_batchnorm_ex cudnn_seq_data cudnn_error_callback)
DNN_LEGACY_TESTS += $(OUT)/cudnn_im2col $(OUT)/cudnn_normalization $(OUT)/cudnn_derive_filter_regression $(OUT)/cudnn_rnn_descriptor
DNN_LEGACY_TESTS += $(OUT)/cudnn_batchnorm_inference_mixed_gpu
DNN_LEGACY_TESTS += $(OUT)/cudnn_spatial_transformer_gpu $(OUT)/cudnn_runtime_error
DNN_LEGACY_TESTS += $(OUT)/cudnn_divnorm_cpu_oracle $(OUT)/cudnn_divnorm_gpu
DNN_LEGACY_TESTS += $(OUT)/cudnn_gnn_agg_simple_cuda $(OUT)/cudnn_gnn_agg_maxmin_cuda $(OUT)/cudnn_ctc_gpu_regression
DNN_LEGACY_TESTS += $(OUT)/cudnn_reorder_filter_gpu
DNN_LEGACY_TESTS += $(OUT)/cudnn_causal_conv1d_gpu_regression $(OUT)/cudnn_causal_conv1d_nwh_gpu_regression
WARNINGS = -Wall -Wextra -Werror
LOCAL_LINK = -L"$(OUT)" -Wl,-rpath,@loader_path
DRIVER_SOURCES = driver_state_lock.c backend.c va_guard.c context_thread_state.c cuda_subset.c context_local_storage.c cuda_user_object.c cuda_graph.c device_info.c pitched_alloc.c module_image.c fatbin_image.c ptx_loader.c driver_link.c driver_library.c cubin_entries.c driver_entrypoints.c driver_copy3d.c
DRIVER_SOURCES += calibrated_clock.c kernel_trace_queue.c trace_correlation.c cupti_activity_scope_bridge.c
RUNTIME_SOURCES = runtime_api.c runtime_user_object.c runtime_entrypoints.c runtime_launch.c runtime_library.c runtime_pci.c runtime_pitched_alloc.c runtime_copy2d.c runtime_capabilities.c runtime_host_register.c runtime_occupancy.c runtime_memory_pool.c
ELF_HOST = ../dlss/elfhost.c ../dlss/lnxlibc.c
ELF_HEADERS = ../dlss/elfhost.h ../dlss/lnxlibc.h
ZSTD_DIR = ../dlss/zstd
ZSTD_SOURCES = $(wildcard $(ZSTD_DIR)/common/*.c $(ZSTD_DIR)/decompress/*.c)
ZSTD_HEADERS = $(wildcard $(ZSTD_DIR)/*.h $(ZSTD_DIR)/common/*.h $(ZSTD_DIR)/decompress/*.h)
ALIASES = $(OUT)/libcuda.dylib $(OUT)/libcudart.dylib $(OUT)/libcublas.dylib $(OUT)/libcublasLt.dylib $(OUT)/libcudnn.dylib $(OUT)/libcufft.dylib $(OUT)/libcurand.dylib $(OUT)/libcusparse.dylib $(OUT)/libcusolver.dylib $(OUT)/libnvvm.dylib $(OUT)/libnvrtc.dylib $(OUT)/libnvJitLink.dylib
CUPTI = $(OUT)/libcupti_nvk.dylib
CUPTI_SOURCES = cupti/activity_transport.c cupti/activity_api_scope.c cupti/activity_cuda_bridge.c cupti/trace_activity_adapter.c
CUPTI_HEADERS = include/cupti.h include/cupti_activity.h include/cupti_result.h include/cupti_version.h cupti_activity_scope_abi.h kernel_trace_record.h $(wildcard cupti/*.h)
ALIASES += $(OUT)/libcupti.dylib

.PHONY: all test test-user-object-host test-graph-user-object-host test-graph-add-kernel-runtime-host test-user-object-abi test-user-object-runtime-abi test-device-reset test-driver-proc-address test-cudnn-pooling test-cudnn-norm test-cudnn-norm-frontend test-cudnn-norm-backward test-cudnn-norm-backward-frontend test-cudnn-sdpa test-cudnn-sdpa-frontend test-nvrtc-compile-run test-numba-nvrtc test-nvrtc-lto test-nvjitlink-public test-legacy-argument-sizes test-device-max-allocation-size test-occupancy-oracle test-cublas-batched test-cublas-strsm-batched test-cublas-geqrf-batched test-cublas-gels-batched test-cusolver-lu test-ptx test-cudnn-frontend test-link test-external-call test-nvvm test-nvvm-gpu test-numba-jit test-numba-libdevice probe
.PHONY: test-context-thread-state-host test-cusparse-bsrsv2 test-cusparse-bsrsv2-static
.PHONY: test-stream-metadata-host test-stream-metadata-gpu test-stream-metadata-gpu-ptds
.PHONY: test-stream-capture-dependencies-host test-stream-capture-dependencies-abi
.PHONY: test-backend-fence-wait-host
.PHONY: test-cufft-thread-safety-host
.PHONY: test-graph-kernel-extra-official-abi test-graph-kernel-node-params-official-abi
.PHONY: test-graph-host-nodes-gpu test-graph-host-nodes-official-abi
.PHONY: test-cufft-rank3-cpu test-cufft-rank3-real-cpu test-cufft-rank3-real-gpu
.PHONY: test-cufft-rank3-real64-cpu test-cufft-rank3-real64-abi test-cufft-rank3-real64-gpu
.PHONY: test-cufft-estimate-cpu
.PHONY: test-cusolver-host-registry-threads
.PHONY: test-cusparse-host-threads
.PHONY: test-cusparse-bsrsm2-static
.PHONY: test-cusolver-qr test-cusolver-gesvd test-cusolver-gesvd-static test-nvrtc-extended test-nvrtc-pch-artifact
.PHONY: test-cusolver-eigen test-cusolver-eigen-static test-cusolver-syevj test-cusolver-gesvda test-cusolver-gesvda-static
.PHONY: test-cusolver-complex-gesvd test-cusolver-complex-gesvd-static
.PHONY: test-cusolver-sytrf-cpu test-cusolver-sytrf-abi
.PHONY: test-cusolver-sytrf-kernel-cpu test-cusolver-sytrf-gpu
.PHONY: test-cusolver-sytrs-gpu
.PHONY: test-graph-runtime-kernel-node-params-host test-graph-runtime-kernel-node-params-official-abi test-graph-runtime-kernel-node-params-gpu
.PHONY: test-cusolver-gesvdj test-cusolver-gesvdj-static
.PHONY: test-context-local-storage
all: $(OUT)/cufft_library_metadata
all: $(OUT)/cufft_plan_many64_abi $(OUT)/cufft_plan_many64_gpu $(OUT)/driver_module_introspection
all: $(OUT)/cufft_rank3_cpu $(OUT)/cufft_rank3_real_cpu $(OUT)/cufft_plan3d_abi $(OUT)/cufft_plan3d_c2c_gpu $(OUT)/cufft_plan3d_z2z_gpu $(OUT)/cufft_plan3d_real_gpu
all: $(OUT)/cufft_rank3_real64_cpu $(OUT)/cufft_rank3_real64_abi.o $(OUT)/cufft_plan3d_real64_gpu $(OUT)/cufft_plan3d_padded_gpu
all: $(OUT)/cufft_estimate_cpu $(OUT)/cufft_embedded_complex_gpu
all: $(OUT)/stream_metadata_identity_gpu $(OUT)/stream_metadata_identity_gpu_ptds
all: $(OUT)/cuda_jit_flags_gpu $(OUT)/driver_link_max_registers_gpu $(OUT)/cudnn_batchnorm_training_mixed_gpu $(OUT)/cudnn_batchnorm_rank5_gpu $(OUT)/cudnn_batchnorm_inference_rank5_gpu $(OUT)/cudnn_activation_rank5_gpu $(OUT)/cudnn_transform_tensor_rank5_gpu
all: $(OUT)/pitched_memset $(OUT)/pitched_memset_ptds
all: $(OUT)/driver_memset_16_32 $(OUT)/driver_memset_16_32_ptds
all: $(OUT)/cuda_graph_memset_nodes
all: $(OUT)/stream_capture_dependencies_cpu $(OUT)/stream_capture_to_graph_cpu $(OUT)/stream_capture_to_graph_rtx $(OUT)/stream_capture_dependencies_resolver
all: $(OUT)/driver_copy2d $(OUT)/driver_copy2d_ptds $(OUT)/cusolver_potri $(OUT)/cublas_reductions_double $(OUT)/nvrtc_pch_artifact $(OUT)/cusolver_ormqr $(OUT)/driver_copy3d $(OUT)/driver_copy3d_ptds $(OUT)/cublas_vectors_double $(OUT)/cusparse_spsv $(OUT)/cusparse_spgemm $(OUT)/fft_plan_many $(OUT)/cudnn_tensor_utilities $(OUT)/cublas_reductions $(OUT)/cusolver_orgqr $(OUT)/cublas_vectors $(OUT)/cusparse_coo $(OUT)/fft_double $(OUT)/cudnn_op_tensor $(OUT)/cusolver_qr $(OUT)/nvrtc_extended_abi $(OUT)/pitched_copy3d $(OUT)/pitched_copy3d_ptds $(OUT)/curand_philox
all: $(OUT)/cusolver_gesvd_gpu
all: $(OUT)/cusolver_complex_gesvd_gpu
all: $(OUT)/driver_vmm $(OUT)/runtime_graph_dependencies $(OUT)/graph_dot $(OUT)/fft_xt_workarea
all: $(DNN_LEGACY_TESTS)
all: $(OUT)/cudnn_folded_conv_backward_data_probe $(OUT)/cudnn_conv2d_backward_fft_gpu
all: $(OUT)/cusparse_legacy_gpu $(OUT)/cusparse_sddmm_gpu $(OUT)/cusparse_legacy_sort_gpu
all: $(OUT)/cudnn_graph_cuda
all: $(OUT)/cuda_graph_clone $(OUT)/cuda_graph_child $(OUT)/cuda_graph_mutation $(OUT)/cuda_graph_node_enabled $(OUT)/cudnn_rnn_lstm_f32_cuda $(OUT)/cublas_dgemm_double_gpu
all: $(OUT)/cublas_complex_gemm_gpu
all: $(OUT)/cudnn_rnn_lstm_training_f32_cuda
all: $(OUT)/cusolver_cholesky_batched_gpu $(OUT)/cusolver_complex_cholesky_gpu $(OUT)/cudnn_gnn_mha_gat_cuda
all: $(OUT)/cudnn_gnn_mha_gat_v2_cuda $(OUT)/cudnn_gnn_mha_gat_v2_backward_cuda $(OUT)/cudnn_attn_f32_gpu_regression $(OUT)/cudnn_mha_training_f32_gpu_regression $(OUT)/cublas_complex_dot_gpu
all: $(OUT)/cusparse_spsm_gpu $(OUT)/cusparse_legacy_csr_sort_gpu $(OUT)/cusolver_xgeqrf_generic_gpu
all: $(OUT)/cudnn_b2b_causal_conv1d_gpu $(OUT)/cudnn_rnn_tanh_f32_cuda $(OUT)/cuda_graph_node_set_params
all: $(OUT)/cublas_complex_gemv_gpu $(OUT)/cublas_gemv_strided_batched_gpu $(OUT)/cudnn_gnn_mha_gat_backward_cuda
all: $(OUT)/nvrtc_flow_callback $(OUT)/nvrtc_type_name
all: $(OUT)/cusolver_complex_geqrf_gpu
all: $(OUT)/cuda_graph_kernel_node_params_runtime_gpu $(OUT)/cuda_graph_kernel_node_params_gpu $(OUT)/cuda_graph_exec_kernel_params $(OUT)/cuda_graph_exec_event_setters $(OUT)/cublas_trsm_typed_gpu $(OUT)/cusolver_complex_ungqr_gpu
all: $(OUT)/cudnn_fft_causal_conv1d_gpu $(OUT)/cusparse_bsrmm_gpu $(OUT)/cusparse_csrgeam2_gpu $(OUT)/cusparse_bsrsv2_gpu $(OUT)/cusparse_bsrsv2_complex_gpu $(OUT)/cusparse_bsrsv2_oracle_test
all: $(OUT)/cusparse_bsrsm2_gpu
all: $(OUT)/cudnn_fft_causal_conv1d_backward_gpu $(OUT)/cudnn_legacy_fusedops_bn_finalize_gpu
all: $(OUT)/cudnn_longfft_causal_conv1d_size_query $(OUT)/cudnn_longfft_causal_conv1d_gpu
all: $(OUT)/cudnn_mha_training_projected_f32_gpu_regression
all: $(OUT)/cublas_lu_batched_gpu
all: $(OUT)/cusolver_complex_unmqr_gpu
all: $(OUT)/cusolver_complex_lu_gpu
all: $(OUT)/cusolver_eigen_gpu $(OUT)/cusolver_eigen_oracle_test $(OUT)/cusolver_syevj_gpu
all: $(OUT)/cusolver_gesvda_gpu $(OUT)/cusolver_gesvda_oracle_test
all: $(OUT)/cusolver_sytrs_gpu
all: $(OUT)/cusolver_gesvdj_gpu
all: $(OUT)/cuda_profiler_control
all: $(OUT)/cuda_device_discovery_threads
all: $(OUT)/cuda_host_function
all: $(OUT)/cuda_multihost_graph
all: $(OUT)/generic_address_spaces
all: $(OUT)/cudnn_rnn_tanh_training_f32_cuda
all: $(OUT)/cudnn_rnn_dynamic_f32_cuda
all: $(OUT)/driver_link $(OUT)/nvvm_abi $(OUT)/nvvm_compile $(OUT)/nvvm_vector $(OUT)/device_va_guard
all: $(OUT)/blas_handle $(OUT)/pitched_copy $(OUT)/pitched_alloc $(OUT)/device_pci $(OUT)/device_attributes $(OUT)/default_stream_handles $(OUT)/device_flags $(OUT)/runtime_capabilities $(OUT)/occupancy
all: $(OUT)/graph_memory $(OUT)/memory_pools $(OUT)/device_max_allocation_size $(OUT)/cusparse_spmv $(OUT)/cusparse_spmm $(OUT)/cusolver_cholesky $(OUT)/cusolver_lu $(OUT)/device_reset $(OUT)/cuda_graph
all: $(OUT)/make_module_fatbin $(OUT)/module_fatbin_gpu $(OUT)/driver_library $(OUT)/runtime_library
all: $(OUT)/cuda_kernel_trace_gpu $(OUT)/cupti_runtime_driver_join_gpu
all: $(ALIASES) $(VECTOR) $(GEMM) $(OUT)/function_resources $(OUT)/runtime_matmul $(OUT)/gemm_ex $(OUT)/cublas_gemm_batched_ex $(OUT)/cublas_strsm_batched $(OUT)/cublas_geqrf_batched_gpu $(OUT)/cublas_gels_batched_gpu $(OUT)/cublaslt_matmul $(OUT)/ggml_scale_driver $(OUT)/cudnn_forward $(OUT)/cudnn_backward $(OUT)/cudnn_softmax $(OUT)/cudnn_activation $(OUT)/cudnn_batchnorm $(OUT)/cudnn_graph $(OUT)/cudnn_pooling $(OUT)/cudnn_norm $(OUT)/cudnn_norm_backward $(OUT)/cudnn_sdpa $(OUT)/runtime_vector_add $(CLANG_HOST_TEST) $(OUT)/runtime_launch_config $(OUT)/legacy_argument_sizes $(OUT)/stream_events $(OUT)/library_streams $(OUT)/async_memory $(OUT)/fft $(OUT)/ptxjit $(OUT)/make_nvfatbin $(OUT)/host_register $(OUT)/driver_proc_address $(OUT)/nvrtc_compile_run $(NVRTC_WORKER) $(NVJITLINK_WORKER) $(OUT)/nvrtc_lto $(OUT)/nvjitlink_public

$(OUT):
	mkdir -p "$@"

$(LIB): Makefile $(DRIVER_SOURCES) $(ZSTD_SOURCES) $(ZSTD_HEADERS) driver_state_lock.h backend.h kernel_trace_record.h calibrated_clock.h kernel_trace_queue.h trace_correlation.h cupti_activity_bridge.h cupti_activity_scope_abi.h va_guard.h context_thread_state.h stream_metadata_ids.h cuda_subset.h device_target.h cuda_launch_params_internal.h cuda_user_object.h cuda_graph_internal.h stream_capture_dependencies_internal.h driver_link_internal.h driver_library_internal.h cubin_elf.h cubin_entries.h ptx_loader.h fatbin_image.h module_image_internal.h runtime_internal.h init_coordinator.h include/cuda_runtime_api.h | $(OUT)
	$(CC) $(CPPFLAGS) -I"$(VULKAN_HEADERS)" $(CFLAGS) -std=c11 $(WARNINGS) -DZSTD_DISABLE_ASM \
	    -dynamiclib -Wl,-install_name,@rpath/libcuda_nvk.dylib \
	    '-Wl,-exported_symbol,_cu[A-Z]*' '-Wl,-exported_symbol,_nvkCuModuleLoadCubin' \
	    '-Wl,-exported_symbol,_nvkCuModuleLoadFileWithDigest' \
	    '-Wl,-exported_symbol,_nvkCuSelectFatbinImage' \
	    '-Wl,-exported_symbol,_nvkCuModuleLoadFatbinImage' \
	    '-Wl,-exported_symbol,_nvkCuMemsetPitched' \
	    '-Wl,-exported_symbol,_nvkCuRuntimeLibraryAdopt' \
	    '-Wl,-exported_symbol,_nvkCuRuntimeLibraryResetContext' \
	    '-Wl,-exported_symbol,_nvkCuRuntimeLibraryUnload' \
	    '-Wl,-exported_symbol,_nvkCuFunctionGetParameter*' \
	    '-Wl,-exported_symbol,_nvkCuDeviceGetRuntimeProperties' \
	    '-Wl,-exported_symbol,_nvkCudaDeviceGetMaxAllocationSize' \
	    '-Wl,-exported_symbol,_nvkCuRuntimeSetDeviceFlags' \
	    '-Wl,-exported_symbol,_nvkCuRuntimeEnsureMapHost' \
	    '-Wl,-exported_symbol,_nvkCuRequireContextThread' \
	    '-Wl,-exported_symbol,_nvkCuRuntimeReset' \
	    '-Wl,-exported_symbol,_nvkCudaTrace*' \
	    '-Wl,-exported_symbol,_nvkCudaRegisterActivityScopeHooks' \
	    '-Wl,-exported_symbol,_nvkCudaActivityScopeBegin' \
	    '-Wl,-exported_symbol,_nvkCudaActivityScopeEnd' \
	    '-Wl,-exported_symbol,_nvkCuRuntimeRetainPrimary' \
	    '-Wl,-exported_symbol,_nvk_cuda_graph_validate_replace' \
	    '-Wl,-exported_symbol,_nvk_cuda_graph_replace' \
	    '-Wl,-exported_symbol,_nvkCudaGraphRuntime*' \
	    $(DRIVER_SOURCES) $(ZSTD_SOURCES) $(LDFLAGS) -o "$@"

$(OUT)/context_local_storage_cpu: tests/context_local_storage_cpu.c context_local_storage.c context_local_storage.h cuda_subset.h Makefile
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -I. \
	    tests/context_local_storage_cpu.c context_local_storage.c $(LDFLAGS) -o "$@"

test-context-local-storage: $(OUT)/context_local_storage_cpu
	"$(OUT)/context_local_storage_cpu"

$(RUNTIME): Makefile $(RUNTIME_SOURCES) runtime_internal.h fatbin_image.h include/cuda_runtime_api.h include/cuda_runtime.h include/cuda_profiler_api.h cuda_subset.h cupti_activity_bridge.h cupti_activity_scope_abi.h $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcudart_nvk.dylib \
	    '-Wl,-exported_symbol,_cuda[A-Z]*' '-Wl,-exported_symbol,___cuda*' \
	    $(RUNTIME_SOURCES) $(LOCAL_LINK) -lcuda_nvk $(LDFLAGS) -o "$@"

$(BLAS): Makefile cublas_api.c include/cublas_v2.h include/library_types.h include/cuda_runtime_api.h cuda_subset.h kernels/cublas/reductions_abi.h $(BLAS_REDUCTIONS_KERNEL) kernels/cublas/reductions_double_abi.h $(BLAS_REDUCTIONS_DOUBLE_KERNEL) kernels/cublas/vectors_abi.h $(BLAS_VECTORS_KERNEL) kernels/cublas/vectors_double_abi.h $(BLAS_VECTORS_DOUBLE_KERNEL) kernels/cublas/strsm_batched_abi.h kernels/cublas/geqrf_batched_abi.h $(BLAS_GEQRF_BATCHED_KERNEL) kernels/cublas/gels_batched_abi.h $(BLAS_GELS_BATCHED_KERNEL) kernels/cublaslt/gemm_batched_ptrarray_abi.h kernels/cublaslt/gemm_type_codes.h $(BLAS_BATCHED_KERNEL) $(BLAS_STRSM_BATCHED_KERNEL) $(RUNTIME) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcublas_nvk.dylib '-Wl,-exported_symbol,_cublas*' \
	    cublas_api.c $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(BLASLT): Makefile cublaslt_desc.c cublaslt_matmul.c cublaslt_internal.h cublaslt_overlap.h kernels/cublaslt/gemm_abi.h include/cublasLt.h include/cublas_v2.h include/library_types.h include/cuda_runtime_api.h cuda_subset.h $(RUNTIME) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcublasLt_nvk.dylib '-Wl,-exported_symbol,_cublasLt*' \
	    cublaslt_desc.c cublaslt_matmul.c $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(OUT)/libcublasLt.dylib: $(BLASLT)
	ln -sfn libcublasLt_nvk.dylib "$@"

$(OUT)/cudnn_%.o: cudnn_%.c Makefile $(DNN_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -c "$<" -o "$@"

$(OUT)/cudnn_%.o: cudnn_%.cpp Makefile $(DNN_HEADERS) | $(OUT)
	$(CXX) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c++17 $(WARNINGS) -c "$<" -o "$@"

$(DNN): $(FFT) $(DNN_BACKWARD_FFT_KERNEL) $(DNN_OBJECTS) $(BLAS) $(RUNTIME) $(LIB) $(NVRTC)
	$(CXX) $(CPPFLAGS) $(CFLAGS) -Iinclude $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcudnn_nvk.dylib '-Wl,-exported_symbol,_cudnn*' \
	    $(DNN_OBJECTS) $(LOCAL_LINK) -lcufft_nvk -lcublas_nvk -lnvrtc_nvk -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(FFT): Makefile cufft_api.c cufft_rank3_internal.c cufft_rank3_internal.h cufft_estimate_internal.c cufft_estimate_internal.h kernels/cufft/fft32_abi.h kernels/cufft/fft64_abi.h kernels/cufft/fft_embedded_abi.h include/cufft.h include/cufftXt.h include/cuda_runtime_api.h cuda_subset.h $(RUNTIME) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcufft_nvk.dylib '-Wl,-exported_symbol,_cufft*' \
	    cufft_api.c cufft_rank3_internal.c cufft_estimate_internal.c $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(OUT)/libcufft.dylib: $(FFT)
	ln -sfn libcufft_nvk.dylib "$@"

$(OUT)/cufft_thread_safety_host: tests/cufft_thread_safety_host.c cufft_api.c cufft_rank3_internal.c cufft_rank3_internal.h cufft_estimate_internal.c cufft_estimate_internal.h include/cufft.h include/cufftXt.h include/cuda_runtime_api.h cuda_subset.h $(RUNTIME) $(LIB) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude -I. -pthread \
	    -ffunction-sections -fdata-sections cufft_api.c cufft_rank3_internal.c cufft_estimate_internal.c \
	    tests/cufft_thread_safety_host.c $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk \
	    $(LDFLAGS) -Wl,-dead_strip -o "$@"

test-cufft-thread-safety-host: $(OUT)/cufft_thread_safety_host
	"$(OUT)/cufft_thread_safety_host"

$(CURAND): Makefile curand_api.c include/curand.h kernels/curand/curand_philox_abi.h $(CURAND_KERNEL) $(RUNTIME) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcurand_nvk.dylib '-Wl,-exported_symbol,_curand*' \
	    curand_api.c $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(OUT)/libcurand.dylib: $(CURAND)
	ln -sfn libcurand_nvk.dylib "$@"

$(OUT)/curand_philox: tests/curand_philox.c include/curand.h $(OUT)/libcurand.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcurand -lcudart $(LDFLAGS) -o "$@"

$(SPARSE): Makefile cusparse_api.c cusparse_threading.c cusparse_legacy.c cusparse_sddmm.c cusparse_internal.h kernels/cusparse/spmv_abi.h kernels/cusparse/spmm_abi.h kernels/cusparse/coo_abi.h kernels/cusparse/spsv_abi.h $(SPSV_KERNEL) kernels/cusparse/spgemm_abi.h $(SPGEMM_KERNEL) kernels/cusparse/legacy_abi.h $(SPARSE_LEGACY_KERNEL) kernels/cusparse/sddmm_abi.h $(SPARSE_SDDMM_KERNEL) include/cusparse.h include/library_types.h include/cuda_runtime_api.h cuda_subset.h $(RUNTIME) $(LIB) cusparse_bsrsv2.c kernels/cusparse/bsrsv2_abi.h $(SPARSE_BSRSV2_KERNEL) kernels/cusparse/bsrsv2_complex.cu kernels/cusparse/bsrsv2_complex_abi.h kernels/cusparse/rebuild-bsrsv2-complex.sh $(SPARSE_BSRSV2_COMPLEX_KERNEL) cusparse_bsrsm2.c kernels/cusparse/bsrsm2_abi.h kernels/cusparse/rebuild-bsrsm2.sh $(SPARSE_BSRSM2_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcusparse_nvk.dylib '-Wl,-exported_symbol,_cusparse*' \
	    cusparse_api.c cusparse_threading.c cusparse_legacy.c cusparse_sddmm.c cusparse_legacy_sort.c cusparse_spsm.c cusparse_bsrmm.c cusparse_bsrsv2.c cusparse_bsrsm2.c $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(SPARSE): cusparse_legacy_sort.c kernels/cusparse/legacy_sort_abi.h $(SPARSE_SORT_KERNEL)
$(SPARSE): cusparse_spsm.c
$(SPARSE): cusparse_bsrmm.c kernels/cusparse/bsrmm_expand.sm_86.cubin kernels/cusparse/bsr_product_abi.h
$(SPARSE): cusparse_bsrsv2.c kernels/cusparse/bsrsv2_abi.h $(SPARSE_BSRSV2_KERNEL)
$(SPARSE): kernels/cusparse/bsrsv2_complex.cu kernels/cusparse/bsrsv2_complex_abi.h kernels/cusparse/rebuild-bsrsv2-complex.sh $(SPARSE_BSRSV2_COMPLEX_KERNEL)

$(SPARSE_BSRSV2_COMPLEX_KERNEL): kernels/cusparse/bsrsv2_complex.cu kernels/cusparse/bsrsv2_complex_abi.h kernels/cusparse/rebuild-bsrsv2-complex.sh | $(OUT)/ptxjit
	PTXJIT="$(PTXJIT)" NVJITLINK="$(NVK_CUDA_NVJITLINK)" LLC="$(LLC)" \
	    CUDA_LLVM_TOOLCHAIN_BIN="$(CUDA_LLVM_TOOLCHAIN_BIN)" \
	    ./kernels/cusparse/rebuild-bsrsv2-complex.sh kernels/cusparse

$(SPARSE): cusparse_bsrsm2.c kernels/cusparse/bsrsm2_abi.h $(SPARSE_BSRSM2_KERNEL)

$(SPARSE_BSRSM2_KERNEL): kernels/cusparse/bsrsm2.cu kernels/cusparse/bsrsm2_abi.h kernels/cusparse/rebuild-bsrsm2.sh | $(OUT)/ptxjit
	PTXJIT="$(PTXJIT)" NVJITLINK="$(NVK_CUDA_NVJITLINK)" LLC="$(LLC)" \
	    CUDA_LLVM_TOOLCHAIN_BIN="$(CUDA_LLVM_TOOLCHAIN_BIN)" \
	    ./kernels/cusparse/rebuild-bsrsm2.sh kernels/cusparse

$(OUT)/libcusparse.dylib: $(SPARSE)
	ln -sfn libcusparse_nvk.dylib "$@"

$(OUT)/cusparse_spmv $(OUT)/cusparse_spmm $(OUT)/cusparse_coo $(OUT)/cusparse_spsv $(OUT)/cusparse_spgemm $(OUT)/cusparse_legacy_gpu $(OUT)/cusparse_legacy_sort_gpu $(OUT)/cusparse_legacy_csr_sort_gpu: $(OUT)/%: tests/%.c tests/cusparse_test_util.h include/cusparse.h include/library_types.h $(OUT)/libcusparse.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcusparse -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusparse_spmv: kernels/cusparse/spmv.sm_86.cubin
$(OUT)/cusparse_spmm: kernels/cusparse/spmm.sm_86.cubin
$(OUT)/cusparse_coo: $(SPMV_COO_KERNEL) $(SPMM_COO_KERNEL)
$(OUT)/cusparse_spsv: $(SPSV_KERNEL)
$(OUT)/cusparse_spgemm: $(SPGEMM_KERNEL)
$(OUT)/cusparse_legacy_gpu: $(SPARSE_LEGACY_KERNEL)

$(OUT)/cusparse_csrgeam2_gpu: tests/cusparse_csrgeam2_gpu.c tests/cusparse_csrgeam2_oracle.c tests/cusparse_csrgeam2_oracle.h include/cusparse.h $(OUT)/libcusparse.dylib $(OUT)/libcudart.dylib $(SPARSE_LEGACY_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" tests/cusparse_csrgeam2_oracle.c \
	    $(LOCAL_LINK) -lcusparse -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusparse_bsrmm_gpu: tests/cusparse_bsrmm_gpu.c tests/cusparse_bsrmm_oracle.c tests/cusparse_bsrmm_oracle.h tests/cusparse_test_util.h include/cusparse.h $(OUT)/libcusparse.dylib $(OUT)/libcudart.dylib kernels/cusparse/bsrmm_expand.sm_86.cubin
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" tests/cusparse_bsrmm_oracle.c \
	    $(LOCAL_LINK) -lcusparse -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusparse_bsrsv2_gpu: tests/cusparse_bsrsv2_gpu.c tests/cusparse_bsrsv2_oracle.c tests/cusparse_bsrsv2_oracle.h tests/cusparse_test_util.h include/cusparse.h $(OUT)/libcusparse.dylib $(OUT)/libcudart.dylib $(SPARSE_BSRSV2_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" tests/cusparse_bsrsv2_oracle.c \
	    $(LOCAL_LINK) -lcusparse -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusparse_bsrsv2_complex_gpu: tests/cusparse_bsrsv2_complex_gpu.c tests/cusparse_test_util.h include/cusparse.h $(OUT)/libcusparse.dylib $(OUT)/libcudart.dylib $(SPARSE_BSRSV2_KERNEL) $(SPARSE_BSRSV2_COMPLEX_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcusparse -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusparse_bsrsv2_oracle_test: tests/cusparse_bsrsv2_oracle.c tests/cusparse_bsrsv2_oracle.h tests/cusparse_bsrsv2_oracle_test.c | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) tests/cusparse_bsrsv2_oracle.c tests/cusparse_bsrsv2_oracle_test.c -lm -o "$@"
$(OUT)/cusparse_legacy_sort_gpu $(OUT)/cusparse_legacy_csr_sort_gpu: $(SPARSE_SORT_KERNEL)

$(OUT)/cusparse_sddmm_gpu: tests/cusparse_sddmm_gpu.c tests/cusparse_sddmm_oracle.c tests/cusparse_sddmm_oracle.h tests/cusparse_test_util.h include/cusparse.h $(OUT)/libcusparse.dylib $(OUT)/libcudart.dylib $(SPARSE_SDDMM_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" tests/cusparse_sddmm_oracle.c \
	    $(LOCAL_LINK) -lcusparse -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusparse_spsm_gpu: tests/cusparse_spsm_gpu.c tests/cusparse_spsm_oracle.c tests/cusparse_spsm_oracle.h tests/cusparse_test_util.h include/cusparse.h $(OUT)/libcusparse.dylib $(OUT)/libcudart.dylib $(SPSV_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" tests/cusparse_spsm_oracle.c \
	    $(LOCAL_LINK) -lcusparse -lcudart $(LDFLAGS) -o "$@"

$(SOLVER): Makefile cusolver_api.c cusolver_gesvdj_impl.inc kernels/cusolver/cholesky_abi.h kernels/cusolver/cholesky.sm_86.cubin kernels/cusolver/lu_abi.h kernels/cusolver/lu.sm_86.cubin kernels/cusolver/geqrf_abi.h $(SOLVER_QR_KERNEL) kernels/cusolver/orgqr_abi.h $(SOLVER_ORGQR_KERNEL) kernels/cusolver/ormqr_abi.h $(SOLVER_ORMQR_KERNEL) kernels/cusolver/potri_abi.h $(SOLVER_POTRI_KERNEL) kernels/cusolver/gesvd_abi.h $(SOLVER_GESVD_KERNEL) include/cusolver_common.h include/cusolverDn.h include/cuda_runtime_api.h cuda_subset.h $(RUNTIME) $(LIB) kernels/cusolver/sytrf_abi.h $(SOLVER_SYTRF_KERNEL) kernels/cusolver/sytrs_abi.h $(SOLVER_SYTRS_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcusolver_nvk.dylib '-Wl,-exported_symbol,_cusolver*' \
	    cusolver_api.c $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(OUT)/libcusolver.dylib: $(SOLVER)
	ln -sfn libcusolver_nvk.dylib "$@"

$(OUT)/cusolver_host_registry_threads: tests/cusolver_host_registry_threads.c $(SOLVER) $(RUNTIME) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -pthread -Iinclude "$<" \
	    $(LOCAL_LINK) -lcusolver_nvk -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

test-cusolver-host-registry-threads: $(OUT)/cusolver_host_registry_threads
	"$(OUT)/cusolver_host_registry_threads"

$(OUT)/cusolver_sytrf_cpu_test: tests/cusolver_sytrf_cpu_test.c kernels/cusolver/sytrf_host.c kernels/cusolver/sytrf_host.h include/cuComplex.h include/library_types.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude \
	    tests/cusolver_sytrf_cpu_test.c kernels/cusolver/sytrf_host.c \
	    -framework Accelerate -lm $(LDFLAGS) -o "$@"

$(OUT)/cusolver_sytrf_abi_fixture.o: tests/cusolver_sytrf_abi_fixture.c include/cusolverDn.h include/cusolver_common.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude -c "$<" -o "$@"

test-cusolver-sytrf-abi: $(OUT)/cusolver_sytrf_abi_fixture.o

$(OUT)/sytrf_host_oracle.o: kernels/cusolver/sytrf_host.c kernels/cusolver/sytrf_host.h include/cuComplex.h include/library_types.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude -c "$<" -o "$@"

$(OUT)/cusolver_sytrf_kernel_oracle: tests/cusolver_sytrf_kernel_oracle.cpp kernels/cusolver/sytrf.cu kernels/cusolver/sytrf_abi.h $(OUT)/sytrf_host_oracle.o
	$(CXX) $(CPPFLAGS) $(CFLAGS) -std=c++17 $(WARNINGS) -Iinclude "$<" $(OUT)/sytrf_host_oracle.o -framework Accelerate -lm $(LDFLAGS) -o "$@"

test-cusolver-sytrf-kernel-cpu: $(OUT)/cusolver_sytrf_kernel_oracle
	"$(OUT)/cusolver_sytrf_kernel_oracle"

test-cusolver-sytrf-cpu: $(OUT)/cusolver_sytrf_cpu_test $(OUT)/cusolver_sytrf_kernel_oracle
	"$(OUT)/cusolver_sytrf_cpu_test"
	"$(OUT)/cusolver_sytrf_kernel_oracle"

$(SOLVER_SYTRS_KERNEL) kernels/cusolver/sytrs.ptx: kernels/cusolver/sytrs.cu kernels/cusolver/sytrs_abi.h kernels/cusolver/rebuild-sytrs.sh | $(OUT)/ptxjit
	PTXJIT="$(abspath $(OUT)/ptxjit)" NVJITLINK="$(NVK_CUDA_NVJITLINK)" \
	    ./kernels/cusolver/rebuild-sytrs.sh
	@test -s "$(SOLVER_SYTRS_KERNEL)" && test -s kernels/cusolver/sytrs.ptx || { echo 'sytrs fixture rebuild did not create the expected PTX and cubin' >&2; exit 1; }

$(SOLVER_SYTRF_KERNEL) kernels/cusolver/sytrf.ptx: kernels/cusolver/sytrf.cu kernels/cusolver/sytrf_abi.h kernels/cusolver/rebuild-sytrf.sh | $(OUT)/ptxjit
	PTXJIT="$(abspath $(OUT)/ptxjit)" NVJITLINK="$(NVK_CUDA_NVJITLINK)" \
	    ./kernels/cusolver/rebuild-sytrf.sh
	@test -s "$(SOLVER_SYTRF_KERNEL)" && test -s kernels/cusolver/sytrf.ptx || { echo 'sytrf fixture rebuild did not create the expected PTX and cubin' >&2; exit 1; }

$(OUT)/cusolver_sytrs_gpu: tests/cusolver_sytrs_gpu.c kernels/cusolver/sytrf_host.c kernels/cusolver/sytrf_host.h kernels/cusolver/sytrs_abi.h include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    kernels/cusolver/sytrf_host.c $(LOCAL_LINK) -lcusolver -lcudart \
	    -framework Accelerate -lm $(LDFLAGS) -o "$@"

test-cusolver-sytrs-gpu: $(OUT)/cusolver_sytrs_gpu $(SOLVER_SYTRF_KERNEL) $(SOLVER_SYTRS_KERNEL)
	NVK_CUSOLVER_SYTRF_CUBIN="$(abspath $(SOLVER_SYTRF_KERNEL))" \
	NVK_CUSOLVER_SYTRS_CUBIN="$(abspath $(SOLVER_SYTRS_KERNEL))" "$(OUT)/cusolver_sytrs_gpu"

test-cusolver-sytrf-gpu: test-cusolver-sytrs-gpu

$(OUT)/cusolver_cholesky: tests/cusolver_cholesky.c include/cusolver_common.h include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcusolver -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusolver_cholesky: $(SOLVER_KERNEL)

$(OUT)/cusolver_cholesky_batched_gpu: tests/cusolver_cholesky_batched_gpu.c tests/cusolver_cholesky_batched_oracle.c tests/cusolver_cholesky_batched_oracle.h include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib $(SOLVER_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" tests/cusolver_cholesky_batched_oracle.c \
	    $(LOCAL_LINK) -lcusolver -lcudart $(LDFLAGS) -o "$@"

$(SOLVER): $(SOLVER_COMPLEX_KERNEL)
$(SOLVER): $(SOLVER_COMPLEX_QR_KERNEL)
$(SOLVER): $(SOLVER_COMPLEX_UNGQR_KERNEL)
$(SOLVER): kernels/cusolver/complex_unmqr_abi.h $(SOLVER_COMPLEX_UNMQR_KERNEL)
$(SOLVER): kernels/cusolver/eigen_abi.h $(SOLVER_EIGEN_KERNEL) kernels/cusolver/eigen.ptx
$(SOLVER): kernels/cusolver/complex_gesvd_abi.h $(SOLVER_COMPLEX_GESVD_KERNEL) kernels/cusolver/complex_gesvd.ptx
$(SOLVER): kernels/cusolver/gesvda_abi.h $(SOLVER_GESVDA_KERNEL) kernels/cusolver/gesvda.ptx
$(SOLVER): kernels/cusolver/gesvdj_abi.h $(SOLVER_GESVDJ_KERNEL) kernels/cusolver/gesvdj.ptx

$(SOLVER_GESVDJ_KERNEL) kernels/cusolver/gesvdj.ptx: kernels/cusolver/gesvdj.cu kernels/cusolver/gesvdj_abi.h kernels/cusolver/rebuild-gesvdj.sh include/cuComplex.h | $(OUT)/ptxjit
	PTXJIT="$(abspath $(OUT)/ptxjit)" NVJITLINK="$(NVK_CUDA_NVJITLINK)" ./kernels/cusolver/rebuild-gesvdj.sh
	@test -s "$(SOLVER_GESVDJ_KERNEL)" && test -s kernels/cusolver/gesvdj.ptx || { echo 'gesvdj fixture rebuild did not create the expected PTX and cubin' >&2; exit 1; }

$(SOLVER_EIGEN_KERNEL) kernels/cusolver/eigen.ptx: kernels/cusolver/eigen.cu kernels/cusolver/eigen_abi.h kernels/cusolver/rebuild-eigen.sh | $(OUT)/ptxjit
	PTXJIT="$(abspath $(OUT)/ptxjit)" NVJITLINK="$(NVK_CUDA_NVJITLINK)" ./kernels/cusolver/rebuild-eigen.sh
	@test -s "$(SOLVER_EIGEN_KERNEL)" && test -s kernels/cusolver/eigen.ptx || { echo 'eigen fixture rebuild did not create the expected PTX and cubin' >&2; exit 1; }

$(SOLVER_COMPLEX_GESVD_KERNEL) kernels/cusolver/complex_gesvd.ptx: kernels/cusolver/complex_gesvd.cu kernels/cusolver/complex_gesvd_abi.h kernels/cusolver/rebuild-complex-gesvd.sh | $(OUT)/ptxjit
	PTXJIT="$(abspath $(OUT)/ptxjit)" NVJITLINK="$(NVK_CUDA_NVJITLINK)" ./kernels/cusolver/rebuild-complex-gesvd.sh
	@test -s "$(SOLVER_COMPLEX_GESVD_KERNEL)" && test -s kernels/cusolver/complex_gesvd.ptx || { echo 'complex GESVD rebuild did not create the expected PTX and cubin' >&2; exit 1; }

$(OUT)/cusolver_complex_gesvd_gpu: tests/cusolver_complex_gesvd_gpu.c include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib $(SOLVER_COMPLEX_GESVD_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcusolver -lcudart -lm $(LDFLAGS) -o "$@"

$(SOLVER_GESVDA_KERNEL) kernels/cusolver/gesvda.ptx: kernels/cusolver/gesvda.cu kernels/cusolver/gesvda_abi.h kernels/cusolver/rebuild-gesvda.sh | $(OUT)/ptxjit
	PTXJIT="$(abspath $(OUT)/ptxjit)" NVJITLINK="$(NVK_CUDA_NVJITLINK)" ./kernels/cusolver/rebuild-gesvda.sh
	@test -s "$(SOLVER_GESVDA_KERNEL)" && test -s kernels/cusolver/gesvda.ptx || { echo 'gesvda fixture rebuild did not create the expected PTX and cubin' >&2; exit 1; }

$(OUT)/cusolver_eigen_oracle_test: tests/cusolver_eigen_oracle_test.c tests/cusolver_eigen_oracle.c tests/cusolver_eigen_oracle.h tests/cusolver_eigen_fixture.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" tests/cusolver_eigen_oracle.c -lm $(LDFLAGS) -o "$@"

$(OUT)/cusolver_gesvda_oracle_test: tests/cusolver_gesvda_oracle_test.c tests/cusolver_gesvda_oracle.c tests/cusolver_gesvda_oracle.h tests/cusolver_eigen_oracle.c tests/cusolver_eigen_oracle.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude -Itests \
	    tests/cusolver_gesvda_oracle.c tests/cusolver_eigen_oracle.c \
	    "$<" -lm $(LDFLAGS) -o "$@"

$(OUT)/cusolver_eigen_gpu: tests/cusolver_eigen_gpu.c tests/cusolver_eigen_oracle.c tests/cusolver_eigen_oracle.h tests/cusolver_eigen_fixture.h include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib $(SOLVER_EIGEN_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" tests/cusolver_eigen_oracle.c \
	    $(LOCAL_LINK) -lcusolver -lcudart -lm $(LDFLAGS) -o "$@"

$(OUT)/cusolver_syevj_gpu: tests/cusolver_syevj_gpu.c tests/cusolver_eigen_oracle.c tests/cusolver_eigen_oracle.h tests/cusolver_eigen_fixture.h include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib $(SOLVER_EIGEN_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude -Itests "$<" tests/cusolver_eigen_oracle.c \
    $(LOCAL_LINK) -lcusolver -lcudart -lm $(LDFLAGS) -o "$@"

$(OUT)/cusolver_gesvda_gpu: tests/cusolver_gesvda_gpu.c include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib $(SOLVER_GESVDA_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcusolver -lcudart -lm $(LDFLAGS) -o "$@"

$(SOLVER): kernels/cusolver/gesvd_abi.h $(SOLVER_GESVD_KERNEL)

$(SOLVER_GESVD_KERNEL): kernels/cusolver/gesvd.cu kernels/cusolver/gesvd_abi.h kernels/cusolver/rebuild-gesvd.sh
	./kernels/cusolver/rebuild-gesvd.sh

$(OUT)/cusolver_gesvdj_gpu: tests/cusolver_gesvdj_gpu.c include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib $(SOLVER_GESVDJ_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcusolver -lcudart -lm $(LDFLAGS) -o "$@"

$(OUT)/cusolver_complex_cholesky_gpu: tests/cusolver_complex_cholesky_gpu.c tests/cusolver_complex_cholesky_oracle.c tests/cusolver_complex_cholesky_oracle.h include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib $(SOLVER_COMPLEX_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" tests/cusolver_complex_cholesky_oracle.c \
	    $(LOCAL_LINK) -lcusolver -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusolver_potri: tests/cusolver_potri.c include/cusolver_common.h include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcusolver -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusolver_potri: $(SOLVER_KERNEL) $(SOLVER_POTRI_KERNEL)

$(OUT)/cusolver_lu: tests/cusolver_lu.c include/cusolver_common.h include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcusolver -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusolver_lu: $(SOLVER_LU_KERNEL)

$(OUT)/cusolver_complex_lu_gpu: tests/cusolver_complex_lu_gpu.c tests/cusolver_complex_lu_oracle.c tests/cusolver_complex_lu_oracle.h include/cusolver_common.h include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib $(SOLVER_LU_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" tests/cusolver_complex_lu_oracle.c \
	    $(LOCAL_LINK) -lcusolver -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusolver_qr: tests/cusolver_qr.c include/cusolver_common.h include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcusolver -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusolver_qr: $(SOLVER_QR_KERNEL)

$(OUT)/cusolver_xgeqrf_generic_gpu: tests/cusolver_xgeqrf_generic_gpu.c tests/cusolver_xgeqrf_generic_oracle.c tests/cusolver_xgeqrf_generic_oracle.h include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib $(SOLVER_QR_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" tests/cusolver_xgeqrf_generic_oracle.c \
	    $(LOCAL_LINK) -lcusolver -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusolver_complex_geqrf_gpu: tests/cusolver_complex_geqrf_gpu.c tests/cusolver_complex_geqrf_oracle.c tests/cusolver_complex_geqrf_oracle.h include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib $(SOLVER_COMPLEX_QR_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" tests/cusolver_complex_geqrf_oracle.c \
	    $(LOCAL_LINK) -lcusolver -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusolver_complex_ungqr_gpu: tests/cusolver_complex_ungqr_gpu.c tests/cusolver_complex_ungqr_oracle.c tests/cusolver_complex_ungqr_oracle.h tests/cusolver_complex_geqrf_oracle.c tests/cusolver_complex_geqrf_oracle.h include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib $(SOLVER_COMPLEX_QR_KERNEL) $(SOLVER_COMPLEX_UNGQR_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" tests/cusolver_complex_ungqr_oracle.c tests/cusolver_complex_geqrf_oracle.c \
	    $(LOCAL_LINK) -lcusolver -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusolver_complex_unmqr_gpu: tests/cusolver_complex_unmqr_gpu.c tests/cusolver_complex_unmqr_oracle.c tests/cusolver_complex_unmqr_oracle.h tests/cusolver_complex_geqrf_oracle.c tests/cusolver_complex_geqrf_oracle.h include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib $(SOLVER_COMPLEX_QR_KERNEL) $(SOLVER_COMPLEX_UNMQR_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    tests/cusolver_complex_unmqr_oracle.c tests/cusolver_complex_geqrf_oracle.c \
	    $(LOCAL_LINK) -lcusolver -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusolver_orgqr: tests/cusolver_orgqr.c include/cusolver_common.h include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcusolver -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusolver_orgqr: $(SOLVER_QR_KERNEL) $(SOLVER_ORGQR_KERNEL)

$(OUT)/cusolver_gesvd_gpu: tests/cusolver_gesvd_gpu.c include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib $(SOLVER_GESVD_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcusolver -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusolver_ormqr: tests/cusolver_ormqr.c include/cusolver_common.h include/cusolverDn.h include/cuda_runtime_api.h $(OUT)/libcusolver.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcusolver -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cusolver_ormqr: $(SOLVER_QR_KERNEL) $(SOLVER_ORMQR_KERNEL)

$(NVVM): Makefile nvvm_api.c nvvm_transport.c $(NVVM_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libnvvm_nvk.dylib '-Wl,-exported_symbol,_nvvm*' \
	    nvvm_api.c nvvm_transport.c $(LDFLAGS) -o "$@"

$(OUT)/libnvvm.dylib: $(NVVM)
	ln -sfn libnvvm_nvk.dylib "$@"

$(NVRTC): Makefile nvrtc_api.c nvrtc_transport.c $(NVRTC_HEADERS) $(NVRTC_WORKER) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libnvrtc_nvk.dylib '-Wl,-exported_symbol,_nvrtc*' \
	    nvrtc_api.c nvrtc_transport.c $(LDFLAGS) -o "$@"

$(OUT)/libnvrtc.dylib: $(NVRTC)
	ln -sfn libnvrtc_nvk.dylib "$@"

$(OUT)/nvrtc_extended_abi: tests/nvrtc_extended_abi.c include/nvrtc.h $(OUT)/libnvrtc.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lnvrtc $(LDFLAGS) -o "$@"

$(OUT)/nvrtc_pch_artifact: tests/nvrtc_pch_artifact.c include/nvrtc.h $(OUT)/libnvrtc.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -pthread -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lnvrtc $(LDFLAGS) -o "$@"

$(OUT)/nvrtc_flow_callback: tests/nvrtc_flow_callback.c include/nvrtc.h $(OUT)/libnvrtc.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lnvrtc $(LDFLAGS) -o "$@"

$(OUT)/nvrtc_type_name: tests/nvrtc_type_name.cpp include/nvrtc.h | $(OUT)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -Iinclude -std=c++17 $(WARNINGS) "$<" $(LDFLAGS) -o "$@"

.PHONY: test-nvrtc-flow-callback
test-nvrtc-flow-callback: $(OUT)/nvrtc_flow_callback $(OUT)/nvrtc_type_name
	"$(OUT)/nvrtc_flow_callback"
	"$(OUT)/nvrtc_type_name"

test-nvrtc-pch-artifact: $(OUT)/nvrtc_pch_artifact
	"$(OUT)/nvrtc_pch_artifact"

test-nvrtc-extended: $(OUT)/nvrtc_extended_abi
	"$(OUT)/nvrtc_extended_abi" --compile-optix

$(NVJITLINK): Makefile nvjitlink_api.c nvjitlink_transport.c $(NVJITLINK_HEADERS) $(NVJITLINK_WORKER) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib -pthread \
	    -Wl,-install_name,@rpath/libnvJitLink_nvk.dylib '-Wl,-exported_symbol,_nvJitLink*' \
	    '-Wl,-exported_symbol,___nvJitLink*_12_9' \
	    nvjitlink_api.c nvjitlink_transport.c $(LDFLAGS) -o "$@"

$(OUT)/libnvJitLink.dylib: $(NVJITLINK)
	ln -sfn libnvJitLink_nvk.dylib "$@"

$(CUPTI): Makefile $(CUPTI_SOURCES) $(CUPTI_HEADERS) cuda_subset.h cupti/public_cupti_exports.list | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -I. -std=c11 $(WARNINGS) -dynamiclib -pthread \
	    -Wl,-install_name,@rpath/libcupti_nvk.dylib \
	    -Wl,-exported_symbols_list,cupti/public_cupti_exports.list \
	    $(CUPTI_SOURCES) $(LDFLAGS) -o "$@"

$(OUT)/libcupti.dylib: $(CUPTI)
	ln -sfn libcupti_nvk.dylib "$@"

$(NVJITLINK_WORKER): Makefile kernels/nvjitlink_worker.c nvjitlink_internal.h nvjitlink_wire.h kernels/nvvm_locale.c kernels/nvvm_locale.h $(ELF_HOST) $(ELF_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I. -Iinclude -Ikernels -I../dlss -D_DARWIN_C_SOURCE -std=gnu11 $(WARNINGS) \
	    kernels/nvjitlink_worker.c kernels/nvvm_locale.c $(ELF_HOST) -liconv -pthread $(LDFLAGS) -o "$@"

$(NVRTC_WORKER): Makefile kernels/nvrtc_compile.c kernels/nvrtc_vendor.c kernels/nvrtc_vendor.h kernels/nvvm_locale.c kernels/nvvm_locale.h $(NVRTC_HEADERS) $(ELF_HOST) $(ELF_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I. -Iinclude -Ikernels -I../dlss -D_DARWIN_C_SOURCE -std=gnu11 $(WARNINGS) \
	    kernels/nvrtc_compile.c kernels/nvrtc_vendor.c kernels/nvvm_locale.c $(ELF_HOST) -liconv -pthread $(LDFLAGS) -o "$@"

$(OUT)/nvrtc_compile_run: tests/nvrtc_compile_run.c include/nvrtc.h include/cuda_runtime_api.h include/cuda.h cuda_subset.h $(NVRTC) $(RUNTIME) $(LIB) $(OUT)/libnvrtc.dylib $(OUT)/libcudart.dylib $(OUT)/libcuda.dylib $(NVRTC_WORKER)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -pthread "$<" \
	    $(LOCAL_LINK) -lnvrtc -lcudart -lcuda $(LDFLAGS) -o "$@"

test-nvrtc-compile-run: $(OUT)/nvrtc_compile_run $(NVRTC_WORKER) $(OUT)/ptxjit
	@test -f "$(NVK_CUDA_NVJITLINK)" || { echo 'set NVK_CUDA_NVJITLINK to a compatible nvJitLink library' >&2; exit 1; }
	NVK_CUDA_NVJITLINK="$(NVK_CUDA_NVJITLINK)" NVK_CUDA_SDK_BIN="$(abspath $(OUT))" "$(OUT)/nvrtc_compile_run"

test-numba-nvrtc: $(LIB) $(RUNTIME) $(NVVM) $(NVRTC) $(NVRTC_WORKER) $(OUT)/nvvm_compile $(OUT)/ptxjit tests/numba_nvrtc.py numba-cuda-python
	NVK_CUDA_SDK_BIN="$(abspath $(OUT))" NUMBA_CUDA_INCLUDE_PATH="$(NUMBA_CUDA_INCLUDE_PATH)" NVK_CUDA_NVJITLINK="$(NVK_CUDA_NVJITLINK)" ./numba-cuda-python tests/numba_nvrtc.py

$(OUT)/nvrtc_lto: tests/nvrtc_lto.c $(NVRTC_HEADERS) $(NVRTC) $(OUT)/libnvrtc.dylib $(NVRTC_WORKER)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lnvrtc $(LDFLAGS) -o "$@"

test-nvrtc-lto: $(OUT)/nvrtc_lto $(NVRTC_WORKER)
	NVK_CUDA_SDK_BIN="$(abspath $(OUT))" "$(OUT)/nvrtc_lto" $(if $(NVRTC_LTO_EMIT_DIR),--emit-dir "$(NVRTC_LTO_EMIT_DIR)")

$(OUT)/nvjitlink_public: tests/nvjitlink_public.c $(NVJITLINK_HEADERS) include/cuda.h cuda_subset.h $(NVJITLINK) $(LIB) $(OUT)/libnvJitLink.dylib $(OUT)/libcuda.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lnvJitLink -lcuda $(LDFLAGS) -o "$@"

test-nvjitlink-public: $(OUT)/nvjitlink_public $(NVJITLINK_WORKER)
	@test -f "$(NVK_CUDA_NVJITLINK)" || { echo 'set NVK_CUDA_NVJITLINK to a compatible nvJitLink library' >&2; exit 1; }
	NVK_CUDA_SDK_BIN="$(abspath $(OUT))" NVK_CUDA_NVJITLINK="$(NVK_CUDA_NVJITLINK)" \
	    "$(OUT)/nvjitlink_public" $(if $(NVJITLINK_LTO_DIR),--lto-dir "$(NVJITLINK_LTO_DIR)")

$(OUT)/nvvm_compile: Makefile kernels/nvvm_compile.c kernels/nvvm_llvm.c kernels/nvvm_vendor.c kernels/nvvm_locale.c kernels/nvvm_locale.h kernels/nvvm_engine.h $(NVVM_HEADERS) $(ELF_HOST) $(ELF_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I../dlss -D_DARWIN_C_SOURCE -std=gnu11 $(WARNINGS) \
	    kernels/nvvm_compile.c kernels/nvvm_llvm.c kernels/nvvm_vendor.c kernels/nvvm_locale.c $(ELF_HOST) -liconv $(LDFLAGS) -o "$@"

$(OUT)/nvvm_abi: tests/nvvm_compile.c include/nvvm.h $(OUT)/libnvvm.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lnvvm $(LDFLAGS) -o "$@"

$(OUT)/nvvm_vector: tests/nvvm_vector.c include/nvvm.h cuda_subset.h $(OUT)/libnvvm.dylib $(OUT)/libcuda.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lnvvm -lcuda $(LDFLAGS) -o "$@"

$(OUT)/driver_link: tests/driver_link.c cuda_subset.h $(OUT)/libcuda.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcuda $(LDFLAGS) -o "$@"

$(OUT)/driver_proc_address: tests/driver_proc_address.c cuda_subset.h include/cuda.h include/cuda_runtime_api.h $(OUT)/libcuda.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcuda_nvk -lcudart_nvk $(LDFLAGS) -o "$@"

$(OUT)/stream_metadata_identity_gpu_ptds: PTDS_FLAGS = -DCUDA_API_PER_THREAD_DEFAULT_STREAM
$(OUT)/stream_metadata_identity_gpu $(OUT)/stream_metadata_identity_gpu_ptds: tests/stream_metadata_identity_gpu.c include/cuda.h include/cuda_runtime_api.h $(OUT)/libcuda.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(PTDS_FLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -pthread -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(OUT)/driver_memset_16_32_ptds: PTDS_FLAGS = -DCUDA_API_PER_THREAD_DEFAULT_STREAM
$(OUT)/driver_memset_16_32 $(OUT)/driver_memset_16_32_ptds: tests/driver_memset_16_32.c include/cuda.h $(OUT)/libcuda.dylib
	$(CC) $(CPPFLAGS) $(PTDS_FLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcuda_nvk $(LDFLAGS) -o "$@"

test-stream-metadata-gpu: $(OUT)/stream_metadata_identity_gpu
	"$(OUT)/stream_metadata_identity_gpu"

test-stream-metadata-gpu-ptds: $(OUT)/stream_metadata_identity_gpu_ptds
	"$(OUT)/stream_metadata_identity_gpu_ptds"

$(OUT)/cuda_user_object_host: tests/cuda_user_object_host.c cuda_user_object.c cuda_user_object.h cuda_subset.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude -pthread \
	    tests/cuda_user_object_host.c cuda_user_object.c $(LDFLAGS) -o "$@"

test-user-object-host: $(OUT)/cuda_user_object_host
	"$(OUT)/cuda_user_object_host"

$(OUT)/cuda_graph_user_object_host: tests/cuda_graph_user_object_host.c runtime_user_object.c driver_state_lock.c driver_state_lock.h cuda_graph.c cuda_graph_internal.h cuda_launch_params_internal.h stream_capture_dependencies_internal.h cuda_user_object.c cuda_user_object.h cuda_subset.h runtime_internal.h include/cuda_runtime_api.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude -I. \
	    -ffunction-sections -fdata-sections -pthread \
	    tests/cuda_graph_user_object_host.c runtime_user_object.c driver_state_lock.c cuda_graph.c cuda_user_object.c \
	    -Wl,-dead_strip $(LDFLAGS) -o "$@"

test-graph-user-object-host: $(OUT)/cuda_graph_user_object_host
	"$(OUT)/cuda_graph_user_object_host"

test-graph-kernel-extra-official-abi:
	@test -f "$(OFFICIAL_CUDA_12_9_INCLUDE)/cuda.h" && \
	    test -f "$(OFFICIAL_CUDA_12_9_NVCC_INCLUDE)/crt/host_defines.h" || \
	    { echo "Set OFFICIAL_CUDA_12_9_INCLUDE and OFFICIAL_CUDA_12_9_NVCC_INCLUDE to the CUDA 12.9 headers" >&2; exit 2; }
	$(CC) $(CPPFLAGS) -std=c11 $(WARNINGS) -fsyntax-only \
	    -isystem "$(OFFICIAL_CUDA_12_9_INCLUDE)" \
	    -isystem "$(OFFICIAL_CUDA_12_9_NVCC_INCLUDE)" \
	    tests/cuda_graph_packed_extra_official_abi.c

test-graph-kernel-node-params-official-abi:
	@test -f "$(OFFICIAL_CUDA_12_9_INCLUDE)/cuda.h" || \
	    { echo "Set OFFICIAL_CUDA_12_9_INCLUDE to the CUDA 12.9 include directory" >&2; exit 2; }
	$(CC) $(CPPFLAGS) -std=c11 $(WARNINGS) -fsyntax-only \
	    -isystem "$(OFFICIAL_CUDA_12_9_INCLUDE)" -D__CUDA_API_VERSION_INTERNAL \
	    -DNVK_TEST_DRIVER_V1 tests/cuda_graph_kernel_node_params_official_abi.c
	$(CC) $(CPPFLAGS) -std=c11 $(WARNINGS) -fsyntax-only \
	    -isystem "$(OFFICIAL_CUDA_12_9_INCLUDE)" \
	    tests/cuda_graph_kernel_node_params_official_abi.c

$(OUT)/cuda_graph_add_kernel_runtime_host: tests/cuda_graph_add_kernel_runtime_host.c runtime_api.c runtime_internal.h include/cuda_runtime_api.h cuda_subset.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude -I. \
	    -ffunction-sections -fdata-sections tests/cuda_graph_add_kernel_runtime_host.c runtime_api.c \
	    -Wl,-dead_strip $(LDFLAGS) -o "$@"

test-graph-add-kernel-runtime-host: $(OUT)/cuda_graph_add_kernel_runtime_host
	"$(OUT)/cuda_graph_add_kernel_runtime_host"

$(OUT)/cuda_graph_kernel_node_params_runtime_host: tests/cuda_graph_kernel_node_params_runtime_host.c runtime_api.c runtime_internal.h include/cuda_runtime_api.h cuda_subset.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude -I. \
	    -ffunction-sections -fdata-sections tests/cuda_graph_kernel_node_params_runtime_host.c runtime_api.c \
	    -Wl,-dead_strip $(LDFLAGS) -o "$@"

test-graph-runtime-kernel-node-params-host: $(OUT)/cuda_graph_kernel_node_params_runtime_host
	"$(OUT)/cuda_graph_kernel_node_params_runtime_host"

test-graph-runtime-kernel-node-params-official-abi:
	@test -f "$(OFFICIAL_CUDA_12_9_INCLUDE)/cuda_runtime_api.h" || \
	    { echo "Set OFFICIAL_CUDA_12_9_INCLUDE to the CUDA 12.9 Runtime include directory" >&2; exit 2; }
	@test -f "$(OFFICIAL_CUDA_12_9_NVCC_INCLUDE)/crt/host_defines.h" || \
	    { echo "Set OFFICIAL_CUDA_12_9_NVCC_INCLUDE to the CUDA 12.9 NVCC include directory" >&2; exit 2; }
	$(CC) $(CPPFLAGS) -std=c11 $(WARNINGS) -fsyntax-only \
	    -isystem "$(OFFICIAL_CUDA_12_9_INCLUDE)" \
	    -isystem "$(OFFICIAL_CUDA_12_9_NVCC_INCLUDE)" \
	    tests/cuda_graph_runtime_kernel_node_params_official_abi.c

$(OUT)/cuda_user_object_abi_host: tests/cuda_user_object_abi.c cuda_subset.h include/cuda.h $(LIB) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcuda_nvk $(LDFLAGS) -o "$@"

test-user-object-abi: $(OUT)/cuda_user_object_abi_host
	"$(OUT)/cuda_user_object_abi_host"

$(OUT)/cuda_user_object_runtime_abi: tests/cuda_user_object_runtime_abi.c $(RUNTIME) $(LIB) | $(OUT)
	@test -f "$(OFFICIAL_CUDA_12_9_INCLUDE)/cuda_runtime_api.h" || \
	    { echo "Set OFFICIAL_CUDA_12_9_INCLUDE to the CUDA 12.9 Runtime include directory" >&2; exit 2; }
	@test -f "$(OFFICIAL_CUDA_12_9_NVCC_INCLUDE)/crt/host_defines.h" || \
	    { echo "Set OFFICIAL_CUDA_12_9_NVCC_INCLUDE to the CUDA 12.9 nvcc include directory" >&2; exit 2; }
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -pthread \
	    -I"$(OFFICIAL_CUDA_12_9_INCLUDE)" -I"$(OFFICIAL_CUDA_12_9_NVCC_INCLUDE)" \
	    "$<" $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

test-user-object-runtime-abi: $(OUT)/cuda_user_object_runtime_abi $(OUT)/cuda_user_object_runtime_local_abi.o
	"$(OUT)/cuda_user_object_runtime_abi"

$(OUT)/cuda_user_object_runtime_local_abi.o: tests/cuda_user_object_runtime_local_abi.cpp include/cuda_runtime_api.h | $(OUT)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++14 $(WARNINGS) -Iinclude -c "$<" -o "$@"

$(OUT)/driver_copy3d_ptds: PTDS_FLAGS = -DCUDA_API_PER_THREAD_DEFAULT_STREAM
$(OUT)/driver_copy3d $(OUT)/driver_copy3d_ptds: tests/driver_copy3d.c cuda_subset.h include/cuda.h $(OUT)/libcuda.dylib
	$(CC) $(CPPFLAGS) $(PTDS_FLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcuda $(LDFLAGS) -o "$@"

$(OUT)/driver_copy2d_ptds: PTDS_FLAGS = -DCUDA_API_PER_THREAD_DEFAULT_STREAM
$(OUT)/driver_copy2d $(OUT)/driver_copy2d_ptds: tests/driver_copy2d.c cuda_subset.h include/cuda.h $(OUT)/libcuda.dylib
	$(CC) $(CPPFLAGS) $(PTDS_FLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcuda $(LDFLAGS) -o "$@"

$(OUT)/pitched_copy3d_ptds: PTDS_FLAGS = -DCUDA_API_PER_THREAD_DEFAULT_STREAM
$(OUT)/pitched_copy3d $(OUT)/pitched_copy3d_ptds: tests/pitched_copy3d.c include/cuda_runtime_api.h $(OUT)/libcuda.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(PTDS_FLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcudart -lcuda $(LDFLAGS) -o "$@"

$(OUT)/pitched_memset_ptds: PTDS_FLAGS = -DCUDA_API_PER_THREAD_DEFAULT_STREAM
$(OUT)/pitched_memset $(OUT)/pitched_memset_ptds: tests/pitched_memset.c include/cuda.h include/cuda_runtime_api.h $(OUT)/libcuda.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(PTDS_FLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcudart -lcuda $(LDFLAGS) -o "$@"

$(OUT)/cuda_graph: tests/cuda_graph.c include/cuda.h include/cuda_runtime_api.h $(OUT)/libcuda.dylib $(OUT)/libcudart.dylib
	$(CC) $(CFLAGS) $(WARNINGS) -Iinclude -std=c11 tests/cuda_graph.c \
	    $(LOCAL_LINK) -lcuda -lcudart $(LDFLAGS) -o "$@"

$(OUT)/driver_vmm $(OUT)/runtime_graph_dependencies $(OUT)/graph_dot $(OUT)/cuda_graph_clone $(OUT)/cuda_graph_child $(OUT)/cuda_graph_mutation $(OUT)/cuda_graph_node_set_params $(OUT)/cuda_graph_exec_kernel_params $(OUT)/cuda_graph_kernel_node_params_gpu $(OUT)/cuda_graph_exec_event_setters $(OUT)/cuda_graph_node_enabled: $(OUT)/%: tests/%.c cuda_subset.h include/cuda.h include/cuda_runtime_api.h $(OUT)/libcuda.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcuda -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cuda_graph_exec_kernel_params: kernels/legacy_argument_sizes.sm_86.cubin

$(OUT)/cuda_profiler_control: tests/cuda_profiler_control.c include/cuda_profiler_api.h $(OUT)/libcuda.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcuda -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cuda_device_discovery_threads: tests/cuda_device_discovery_threads.c $(OUT)/libcuda.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -pthread -Iinclude "$<" \
	    $(LOCAL_LINK) -lcuda -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cuda_host_function: tests/cuda_host_function.c cuda_subset.h include/cuda_runtime_api.h $(OUT)/libcuda.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -pthread -Iinclude "$<" \
	    $(LOCAL_LINK) -lcuda -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cuda_multihost_graph: tests/cuda_multihost_graph.c cuda_subset.h include/cuda_runtime_api.h $(OUT)/libcuda.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -pthread -Iinclude "$<" \
	    $(LOCAL_LINK) -lcuda -lcudart $(LDFLAGS) -o "$@"

$(OUT)/generic_address_spaces: tests/generic_address_spaces.c cuda_subset.h $(OUT)/libcuda.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcuda $(LDFLAGS) -o "$@"

.PHONY: test-generic-address-spaces
test-generic-address-spaces: $(OUT)/generic_address_spaces
	"$(OUT)/generic_address_spaces" kernels/generic_address_spaces.sm_86.cubin

test-driver-proc-address: $(OUT)/driver_proc_address
	"$(OUT)/driver_proc_address" "$(KERNEL)"

test-link: $(OUT)/driver_link $(OUT)/ptxjit
	"$(OUT)/driver_link"
	env -u NVK_CUDA_NVJITLINK "$(OUT)/driver_link" --expect-no-compiler

test-external-call: $(OUT)/driver_link $(OUT)/ptxjit
	"$(OUT)/driver_link" --require-external-call

test-nvvm: $(OUT)/nvvm_abi $(OUT)/nvvm_compile
	"$(OUT)/nvvm_abi" $(if $(NVK_CUDA_LIBDEVICE),--libdevice "$(NVK_CUDA_LIBDEVICE)")

test-nvvm-gpu: $(OUT)/nvvm_vector $(OUT)/nvvm_compile $(OUT)/ptxjit
	"$(OUT)/nvvm_vector" --arch compute_86 --expect-target sm_86

test-numba-jit: $(LIB) $(RUNTIME) $(NVVM) $(OUT)/nvvm_compile $(OUT)/ptxjit
	NVK_CUDA_SDK_BIN="$(abspath $(OUT))" ./numba-cuda-python tests/numba_jit.py --nextafter $(if $(NVK_CUDA_LIBNVVM),,--libdevice)

test-numba-libdevice: $(LIB) $(RUNTIME) $(NVVM) $(OUT)/nvvm_compile $(OUT)/ptxjit
	NVK_CUDA_SDK_BIN="$(abspath $(OUT))" ./numba-cuda-python tests/numba_jit.py --nextafter --libdevice

$(OUT)/fft: tests/fft.c include/cufft.h include/cuda_runtime_api.h include/cuda.h cuda_subset.h $(OUT)/libcufft.dylib $(OUT)/libcudart.dylib $(OUT)/libcuda.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcufft -lcuda $(LDFLAGS) -o "$@"

$(OUT)/fft_double: tests/fft_double.c include/cufft.h include/cuda_runtime_api.h include/cuda.h cuda_subset.h $(OUT)/libcufft.dylib $(OUT)/libcudart.dylib $(OUT)/libcuda.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcufft -lcuda $(LDFLAGS) -o "$@"

$(OUT)/cufft_library_metadata: tests/cufft_library_metadata.c include/cufft.h include/cuda_runtime_api.h include/library_types.h $(OUT)/libcufft.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcufft $(LDFLAGS) -o "$@"

$(OUT)/cufft_plan_many64_abi $(OUT)/cufft_plan3d_abi $(OUT)/cufft_estimate_cpu: $(OUT)/%: tests/%.c include/cufft.h $(OUT)/libcufft.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcufft $(LDFLAGS) -o "$@"

$(OUT)/cufft_rank3_cpu: tests/cufft_rank3_cpu.c cufft_rank3_internal.c cufft_rank3_internal.h include/cufft.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude -I. \
	    cufft_rank3_internal.c tests/cufft_rank3_cpu.c -lm $(LDFLAGS) -o "$@"

$(OUT)/cufft_rank3_real_cpu: tests/cufft_rank3_real_cpu.c cufft_rank3_internal.c cufft_rank3_internal.h cufft_estimate_internal.c cufft_estimate_internal.h include/cufft.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude -I. \
	    cufft_rank3_internal.c cufft_estimate_internal.c \
	    tests/cufft_rank3_real_cpu.c -lm $(LDFLAGS) -o "$@"

test-cufft-rank3-cpu: $(OUT)/cufft_rank3_cpu
	"$(OUT)/cufft_rank3_cpu"

test-cufft-rank3-real-cpu: $(OUT)/cufft_rank3_real_cpu
	"$(OUT)/cufft_rank3_real_cpu"

test-cufft-rank3-real-gpu: $(OUT)/cufft_plan3d_real_gpu
	NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$<"

$(OUT)/cufft_rank3_real64_cpu: tests/cufft_rank3_real64_cpu.c cufft_rank3_internal.c cufft_rank3_internal.h cufft_estimate_internal.c cufft_estimate_internal.h include/cufft.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude -I. \
	    cufft_rank3_internal.c cufft_estimate_internal.c \
	    tests/cufft_rank3_real64_cpu.c -lm $(LDFLAGS) -o "$@"

$(OUT)/cufft_rank3_real64_abi.o: tests/cufft_rank3_real64_abi.c include/cufft.h include/cufftXt.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude -I. \
	    -c "$<" -o "$@"

test-cufft-rank3-real64-cpu: $(OUT)/cufft_rank3_real64_cpu
	"$(OUT)/cufft_rank3_real64_cpu"

test-cufft-rank3-real64-abi: $(OUT)/cufft_rank3_real64_abi.o

test-cufft-rank3-real64-gpu: $(OUT)/cufft_plan3d_real64_gpu
	NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$<"

test-cufft-estimate-cpu: $(OUT)/cufft_estimate_cpu
	"$(OUT)/cufft_estimate_cpu"

$(OUT)/fft_plan_many $(OUT)/fft_xt_workarea $(OUT)/cufft_plan_many64_gpu $(OUT)/cufft_plan3d_c2c_gpu $(OUT)/cufft_plan3d_z2z_gpu $(OUT)/cufft_plan3d_real_gpu $(OUT)/cufft_plan3d_real64_gpu $(OUT)/cufft_plan3d_padded_gpu $(OUT)/cufft_embedded_complex_gpu: $(OUT)/%: tests/%.c include/cufft.h include/cufftXt.h include/cuda_runtime_api.h include/cuda.h cuda_subset.h $(OUT)/libcufft.dylib $(OUT)/libcudart.dylib $(OUT)/libcuda.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcufft -lcuda $(LDFLAGS) -o "$@"

$(OUT)/libcuda.dylib: $(LIB)
	ln -sfn libcuda_nvk.dylib "$@"
$(OUT)/libcudart.dylib: $(RUNTIME)
	ln -sfn libcudart_nvk.dylib "$@"
$(OUT)/libcublas.dylib: $(BLAS)
	ln -sfn libcublas_nvk.dylib "$@"
$(OUT)/libcudnn.dylib: $(DNN)
	ln -sfn libcudnn_nvk.dylib "$@"

$(VECTOR) $(GEMM): $(OUT)/%: %.c cuda_subset.h $(LIB) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcuda_nvk $(LDFLAGS) -o "$@"

$(OUT)/function_resources: tests/function_resources.c cuda_subset.h $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcuda_nvk $(LDFLAGS) -o "$@"

$(OUT)/cubin_elf_test: tests/cubin_elf.c cubin_elf.h device_target.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) "$<" -o "$@"

$(OUT)/device_va_guard: tests/device_va_guard.c va_guard.c va_guard.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -I. tests/device_va_guard.c va_guard.c $(LDFLAGS) -o "$@"

$(OUT)/device_max_allocation_size: tests/device_max_allocation_size.c include/cuda.h cuda_subset.h $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcuda_nvk $(LDFLAGS) -o "$@"

test-device-max-allocation-size: $(OUT)/device_max_allocation_size
	"$(OUT)/device_max_allocation_size"

$(OUT)/runtime_launch_config: tests/runtime_launch_config.c include/cuda_runtime.h include/cuda_runtime_api.h $(OUT)/libcuda.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcudart -lcuda $(LDFLAGS) -o "$@"

LEGACY_ARGUMENT_SIZE_FATBIN = kernels/legacy_argument_sizes.sm_86.nvfatbin
$(OUT)/legacy_argument_sizes.o: tests/legacy_argument_sizes.cu tests/clang_host_compat.h $(LEGACY_ARGUMENT_SIZE_FATBIN) include/cuda.h include/cuda_runtime.h include/cuda_runtime_api.h cuda_subset.h | $(OUT)
	$(CXX) $(CPPFLAGS) $(CFLAGS) $(WARNINGS) -x cuda --cuda-host-only --cuda-gpu-arch=sm_86 \
	    -nocudainc -nocudalib -Iinclude -I. -include tests/clang_host_compat.h \
	    -Xclang -fcuda-include-gpubinary -Xclang "$(LEGACY_ARGUMENT_SIZE_FATBIN)" \
	    -c "$<" -o "$@"
	@nm -u "$@" | grep -q '_cudaSetupArgument$$' || { echo 'fixture does not use legacy cudaSetupArgument' >&2; exit 1; }
	@nm -u "$@" | grep -q '_cudaLaunch$$' || { echo 'fixture does not use legacy cudaLaunch' >&2; exit 1; }

$(OUT)/legacy_argument_sizes: $(OUT)/legacy_argument_sizes.o $(RUNTIME) $(LIB)
	$(CXX) "$<" $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

test-legacy-argument-sizes: $(OUT)/legacy_argument_sizes
	"$(OUT)/legacy_argument_sizes"

$(OUT)/pitched_copy $(OUT)/pitched_alloc $(OUT)/device_pci $(OUT)/device_attributes $(OUT)/default_stream_handles $(OUT)/device_flags: $(OUT)/%: tests/%.c include/cuda_runtime_api.h include/cuda.h cuda_subset.h $(OUT)/libcudart.dylib $(OUT)/libcuda.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcudart -lcuda $(LDFLAGS) -o "$@"

$(OUT)/host_register: tests/host_register.c include/cuda_runtime_api.h include/cuda.h cuda_subset.h $(OUT)/libcudart.dylib $(OUT)/libcuda.dylib $(KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcudart -lcuda $(LDFLAGS) -o "$@"

$(OUT)/runtime_capabilities: tests/runtime_capabilities.c include/cuda_runtime_api.h $(OUT)/libcudart.dylib $(OUT)/libcuda.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcudart -lcuda $(LDFLAGS) -o "$@"

$(OUT)/cublaslt_overlap: tests/cublaslt_overlap.c cublaslt_overlap.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) "$<" -o "$@"

$(OUT)/ggml_scale_driver: tests/llama-scale/scale_driver.c include/cuda.h cuda_subset.h $(OUT)/libcuda.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcuda $(LDFLAGS) -o "$@"

$(OUT)/cublas_vectors: tests/cublas_vectors.c include/cublas_v2.h include/cuda_runtime_api.h $(OUT)/libcublas.dylib $(OUT)/libcudart.dylib $(BLAS_VECTORS_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcublas -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cublas_vectors_double: tests/cublas_vectors_double.c include/cublas_v2.h include/cuda_runtime_api.h $(OUT)/libcublas.dylib $(OUT)/libcudart.dylib $(BLAS_VECTORS_DOUBLE_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcublas -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cublas_reductions: tests/cublas_reductions.c include/cublas_v2.h include/cuda_runtime_api.h $(OUT)/libcublas.dylib $(OUT)/libcudart.dylib $(BLAS_REDUCTIONS_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcublas -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cublas_reductions_double: tests/cublas_reductions_double.c include/cublas_v2.h include/cuda_runtime_api.h $(OUT)/libcublas.dylib $(OUT)/libcudart.dylib $(BLAS_REDUCTIONS_DOUBLE_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcublas -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cublaslt_matmul: tests/cublaslt_matmul.c include/cublasLt.h include/cublas_v2.h include/library_types.h include/cuda_runtime_api.h include/cuda.h cuda_subset.h $(OUT)/libcublasLt.dylib $(OUT)/libcudart.dylib $(OUT)/libcuda.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcublasLt -lcudart -lcuda $(LDFLAGS) -o "$@"

$(OUT)/cublaslt_registry_host: tests/cublaslt_registry_host.c cublaslt_desc.c cublaslt_internal.h include/cublasLt.h include/cublas_v2.h include/library_types.h include/cuda_runtime_api.h include/cuda.h cuda_subset.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -I. -std=c11 $(WARNINGS) \
	    tests/cublaslt_registry_host.c cublaslt_desc.c -pthread $(LDFLAGS) -o "$@"

.PHONY: test-cublaslt-registry-host
test-cublaslt-registry-host: $(OUT)/cublaslt_registry_host
	"$(OUT)/cublaslt_registry_host"

$(OUT)/cublas_threading_host: tests/cublas_threading_host.c cublas_api.c include/cublas_v2.h include/library_types.h include/cuComplex.h include/cuda_runtime_api.h include/cuda.h cuda_subset.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) \
	    -ffunction-sections -fdata-sections tests/cublas_threading_host.c \
	    cublas_api.c -Wl,-dead_strip -pthread $(LDFLAGS) -o "$@"

.PHONY: test-cublas-threading-host
test-cublas-threading-host: $(OUT)/cublas_threading_host
	"$(OUT)/cublas_threading_host"

$(OUT)/runtime_matmul $(OUT)/gemm_ex $(OUT)/blas_handle $(OUT)/cublas_dgemm_double_gpu $(OUT)/cublas_complex_gemm_gpu $(OUT)/cublas_complex_dot_gpu $(OUT)/cublas_complex_gemv_gpu $(OUT)/cublas_gemv_strided_batched_gpu $(OUT)/cublas_trsm_typed_gpu: $(OUT)/%: tests/%.c include/cublas_v2.h include/cuComplex.h include/library_types.h include/cuda_runtime_api.h $(OUT)/libcublas.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcublas $(LDFLAGS) -o "$@"

$(BLAS): kernels/cublas/gemm_double_abi.h $(BLAS_GEMM_DOUBLE_KERNEL)
$(BLAS): include/cuComplex.h kernels/cublas/gemm_complex_abi.h $(BLAS_GEMM_COMPLEX_KERNEL)
$(BLAS): kernels/cublas/reductions_complex_abi.h $(BLAS_REDUCTIONS_COMPLEX_KERNEL)
$(BLAS): kernels/cublas/gemv_complex_abi.h $(BLAS_GEMV_COMPLEX_KERNEL)
$(OUT)/cublas_dgemm_double_gpu: $(BLAS_GEMM_DOUBLE_KERNEL)
$(OUT)/cublas_complex_gemm_gpu: $(BLAS_GEMM_COMPLEX_KERNEL)
$(OUT)/cublas_complex_dot_gpu: $(BLAS_REDUCTIONS_COMPLEX_KERNEL)
$(OUT)/cublas_complex_gemv_gpu: $(BLAS_GEMV_COMPLEX_KERNEL)
$(OUT)/cublas_gemv_strided_batched_gpu: $(BLAS_KERNEL) $(BLAS_VECTORS_KERNEL) $(BLAS_VECTORS_DOUBLE_KERNEL) $(BLAS_GEMV_COMPLEX_KERNEL)
$(BLAS): kernels/cublas/trsm_typed_abi.h kernels/cublas/trsm_typed.sm_86.cubin
$(OUT)/cublas_trsm_typed_gpu: tests/cublas_trsm_typed_oracle.h kernels/cublas/trsm_typed.sm_86.cubin

$(BLAS): kernels/cublas/lu_batched_abi.h kernels/cublas/lu_batched.sm_86.cubin
$(OUT)/cublas_lu_batched_gpu: tests/cublas_lu_batched_gpu.c include/cublas_v2.h include/cuComplex.h include/cuda_runtime_api.h $(OUT)/libcublas.dylib $(OUT)/libcudart.dylib kernels/cublas/lu_batched.sm_86.cubin
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcublas $(LDFLAGS) -o "$@"

$(OUT)/cublas_gemm_batched_ex: tests/cublas_gemm_batched_ex.c include/cublas_v2.h include/library_types.h include/cuda_runtime_api.h include/cuda.h $(OUT)/libcublas.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcublas $(LDFLAGS) -o "$@"

$(OUT)/cublas_strsm_batched: tests/cublas_strsm_batched.c include/cublas_v2.h include/library_types.h include/cuda_runtime_api.h include/cuda.h $(OUT)/libcublas.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcublas $(LDFLAGS) -o "$@"

$(OUT)/cublas_geqrf_batched_gpu: tests/cublas_geqrf_batched_gpu.c tests/cusolver_xgeqrf_generic_oracle.c tests/cusolver_xgeqrf_generic_oracle.h tests/cusolver_complex_geqrf_oracle.c tests/cusolver_complex_geqrf_oracle.h include/cublas_v2.h include/cuComplex.h include/cuda_runtime_api.h $(OUT)/libcublas.dylib $(OUT)/libcudart.dylib $(BLAS_GEQRF_BATCHED_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude -Itests \
	    tests/cublas_geqrf_batched_gpu.c tests/cusolver_xgeqrf_generic_oracle.c \
	    tests/cusolver_complex_geqrf_oracle.c $(LOCAL_LINK) \
	    -lcudart -lcublas $(LDFLAGS) -o "$@"

$(OUT)/cublas_gels_batched_gpu: tests/cublas_gels_batched_gpu.c include/cublas_v2.h include/cuComplex.h include/cuda_runtime_api.h $(OUT)/libcublas.dylib $(OUT)/libcudart.dylib $(BLAS_GELS_BATCHED_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcublas $(LDFLAGS) -o "$@"

$(OUT)/cudnn_forward $(OUT)/cudnn_backward $(OUT)/cudnn_softmax $(OUT)/cudnn_activation $(OUT)/cudnn_batchnorm $(OUT)/cudnn_graph $(OUT)/cudnn_graph_cuda $(OUT)/cudnn_norm $(OUT)/cudnn_norm_backward $(DNN_LEGACY_TESTS): $(OUT)/%: tests/%.c $(DNN_HEADERS) include/cuda_runtime_api.h $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CUDNN_TEST_CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcudnn $(CUDNN_TEST_LIBS) $(LDFLAGS) -o "$@"

$(OUT)/cudnn_graph_cuda: CUDNN_TEST_LIBS = -lcuda
$(OUT)/cudnn_graph_cuda: $(OUT)/libcuda.dylib include/cuda.h

$(OUT)/cudnn_rnn_lstm_f32_cuda: tests/cudnn_rnn_lstm_f32_cuda.c tests/cudnn_rnn_lstm_f32_oracle.c tests/cudnn_rnn_lstm_f32_oracle.h tests/cudnn_rnn_lstm_f32_test_data.h $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_RNN_LSTM_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" tests/cudnn_rnn_lstm_f32_oracle.c \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/cudnn_rnn_tanh_f32_cuda: tests/cudnn_rnn_tanh_f32_cuda.c tests/cudnn_rnn_tanh_f32_oracle.c tests/cudnn_rnn_tanh_f32_oracle.h tests/cudnn_rnn_tanh_f32_test_data.h $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_RNN_TANH_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" tests/cudnn_rnn_tanh_f32_oracle.c \
	    $(LOCAL_LINK) -lcudnn -lcudart -lcuda $(LDFLAGS) -o "$@"

$(OUT)/cudnn_rnn_dynamic_f32_cuda: tests/cudnn_rnn_dynamic_f32_cuda.c tests/cudnn_rnn_tanh_f32_oracle.c tests/cudnn_rnn_tanh_f32_oracle.h tests/cudnn_rnn_tanh_f32_test_data.h $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(OUT)/libcuda.dylib $(OUT)/nvrtc_compile
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" tests/cudnn_rnn_tanh_f32_oracle.c \
	    $(LOCAL_LINK) -lcudnn -lcudart -lcuda $(LDFLAGS) -o "$@"

$(OUT)/cudnn_rnn_tanh_training_f32_cuda: tests/cudnn_rnn_tanh_training_f32_cuda.c tests/cudnn_rnn_tanh_f32_oracle.c tests/cudnn_rnn_tanh_f32_oracle.h tests/cudnn_rnn_tanh_f32_test_data.h $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_RNN_TANH_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" tests/cudnn_rnn_tanh_f32_oracle.c \
	    $(LOCAL_LINK) -lcudnn -lcudart -lcuda $(LDFLAGS) -o "$@"

$(OUT)/cudnn_rnn_lstm_training_f32_cuda: tests/cudnn_rnn_lstm_training_f32_cuda.c tests/cudnn_rnn_lstm_backward_f32_oracle.c tests/cudnn_rnn_lstm_backward_f32_oracle.h tests/cudnn_rnn_lstm_f32_test_data.h $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_RNN_LSTM_KERNEL) $(DNN_RNN_LSTM_BACKWARD_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" tests/cudnn_rnn_lstm_backward_f32_oracle.c \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/cudnn_gnn_mha_gat_cuda: tests/cudnn_gnn_mha_gat_cuda.c tests/cudnn_gnn_mha_gat_oracle.c tests/cudnn_gnn_mha_gat_oracle.h $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_GNN_GAT_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" tests/cudnn_gnn_mha_gat_oracle.c \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/cudnn_gnn_mha_gat_backward_cuda: tests/cudnn_gnn_mha_gat_backward_cuda.c tests/cudnn_gnn_mha_gat_backward_oracle.c tests/cudnn_gnn_mha_gat_backward_oracle.h tests/cudnn_gnn_mha_gat_oracle.c tests/cudnn_gnn_mha_gat_oracle.h $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_GNN_GAT_KERNEL) $(DNN_GNN_GAT_BACKWARD_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" tests/cudnn_gnn_mha_gat_backward_oracle.c tests/cudnn_gnn_mha_gat_oracle.c \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/cudnn_gnn_mha_gat_v2_cuda: tests/cudnn_gnn_mha_gat_v2_cuda.c tests/cudnn_gnn_mha_gat_v2_oracle.c tests/cudnn_gnn_mha_gat_v2_oracle.h $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_GNN_GAT_V2_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" tests/cudnn_gnn_mha_gat_v2_oracle.c \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/cudnn_gnn_mha_gat_v2_backward_cuda: tests/cudnn_gnn_mha_gat_v2_backward_cuda.c tests/cudnn_gnn_mha_gat_v2_backward_oracle.c tests/cudnn_gnn_mha_gat_v2_backward_oracle.h tests/cudnn_gnn_mha_gat_v2_oracle.c tests/cudnn_gnn_mha_gat_v2_oracle.h $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_GNN_GAT_V2_KERNEL) $(DNN_GNN_GAT_V2_BACKWARD_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" tests/cudnn_gnn_mha_gat_v2_backward_oracle.c tests/cudnn_gnn_mha_gat_v2_oracle.c \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/cudnn_attn_f32_gpu_regression: tests/cudnn_attn_f32_gpu_regression.c tests/cudnn_attn_f32_oracle.c tests/cudnn_attn_f32_oracle.h $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_ATTN_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" tests/cudnn_attn_f32_oracle.c \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/cudnn_mha_training_f32_gpu_regression: tests/cudnn_mha_training_f32_gpu_regression.c tests/cudnn_mha_training_f32_oracle.c tests/cudnn_mha_training_f32_oracle.h $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(OUT)/libcuda.dylib $(DNN_ATTN_KERNEL) $(DNN_ATTN_TRAINING_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" tests/cudnn_mha_training_f32_oracle.c \
	    $(LOCAL_LINK) -lcudart -lcudnn -lcuda $(LDFLAGS) -o "$@"

$(OUT)/cudnn_mha_training_projected_f32_gpu_regression: tests/cudnn_mha_training_f32_gpu_regression.c tests/cudnn_mha_training_f32_oracle.c tests/cudnn_mha_training_f32_oracle.h $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(OUT)/libcuda.dylib $(DNN_ATTN_KERNEL) $(DNN_ATTN_TRAINING_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude \
	    -DNVK_MHA_TEST_KEY_DIM=2 -DNVK_MHA_TEST_Q_PROJ=4 -DNVK_MHA_TEST_K_PROJ=4 \
	    -DNVK_MHA_TEST_V_PROJ=3 "$<" tests/cudnn_mha_training_f32_oracle.c \
	    $(LOCAL_LINK) -lcudart -lcudnn -lcuda $(LDFLAGS) -o "$@"

$(OUT)/cudnn_b2b_causal_conv1d_gpu: tests/cudnn_b2b_causal_conv1d_gpu.c tests/cudnn_b2b_causal_conv1d_cpu_oracle.c tests/cudnn_test_float16.h $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_B2B_CAUSAL_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/cudnn_fft_causal_conv1d_gpu: tests/cudnn_fft_causal_conv1d_gpu.c tests/cudnn_fft_causal_conv1d_cpu_oracle.c $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_FFT_CAUSAL_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/cudnn_longfft_causal_conv1d_size_query: tests/cudnn_longfft_causal_conv1d_size_query.c $(DNN_HEADERS) $(OUT)/libcudnn.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/cudnn_longfft_causal_conv1d_gpu: tests/cudnn_longfft_causal_conv1d_gpu.c tests/cudnn_long_fft_causal_conv1d_cpu_oracle.c $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_LONGFFT_CAUSAL_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/cudnn_fft_causal_conv1d_backward_gpu: tests/cudnn_fft_causal_conv1d_backward_gpu.c tests/cudnn_fft_causal_conv1d_backward_cpu_oracle.c $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_FFT_CAUSAL_BWD_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/cudnn_legacy_fusedops_bn_finalize_gpu: tests/cudnn_legacy_fusedops_bn_finalize_gpu.c $(DNN_HEADERS) $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_BN_FINALIZE_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Wno-deprecated-declarations -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

$(DNN_POOLING_KERNEL): POOLING_FIXTURE = pooling
$(DNN_RESAMPLE_KERNEL): POOLING_FIXTURE = resample
$(DNN_RESAMPLE3D_KERNEL): POOLING_FIXTURE = resample3d
$(DNN_POOLING_KERNEL) $(DNN_RESAMPLE_KERNEL) $(DNN_RESAMPLE3D_KERNEL): kernels/cudnn/rebuild-pooling-f32.sh kernels/cudnn/pooling_f32.cu kernels/cudnn/pooling_f32_abi.h kernels/cublaslt/gemm_device_helpers.h kernels/cublaslt/gemm_type_codes.h | $(OUT)/ptxjit
	PTXJIT="$(abspath $(OUT)/ptxjit)" NVJITLINK="$(NVK_CUDA_NVJITLINK)" ./kernels/cudnn/rebuild-pooling-f32.sh $(POOLING_FIXTURE)
	@test -s "$@" || { echo 'pooling fixture rebuild did not create the expected cubin' >&2; exit 1; }

$(OUT)/cudnn_pooling: tests/cudnn_pooling.c tests/cudnn_test_float16.h $(DNN_HEADERS) include/cuda_runtime_api.h $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_KERNEL) $(DNN_POOLING_KERNEL) $(DNN_RESAMPLE_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

test-cudnn-pooling: $(OUT)/cudnn_pooling
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_POOLING_CUBIN="$(abspath $(DNN_POOLING_KERNEL))" NVK_CUDNN_RESAMPLE_CUBIN="$(abspath $(DNN_RESAMPLE_KERNEL))" "$(OUT)/cudnn_pooling"

$(OUT)/cudnn_activation: $(DNN_ACTIVATION_KERNEL)
$(OUT)/cudnn_transform_tensor: tests/cudnn_test_float16.h $(DNN_TRANSFORM_TENSOR_KERNEL)
$(OUT)/cudnn_transform_tensor_ex: $(DNN_TRANSFORM_TENSOR_KERNEL)

$(DNN_BACKWARD_FFT_KERNEL): kernels/cudnn/conv2d_backward_fft_f32.cu kernels/cudnn/conv2d_backward_fft_f32_abi.h kernels/cudnn/rebuild-conv2d-backward-fft-f32.sh kernels/cublaslt/verify_cubin.py | $(OUT)/ptxjit
	PTXJIT="$(abspath $(OUT)/ptxjit)" NVJITLINK="$(NVK_CUDA_NVJITLINK)" sh kernels/cudnn/rebuild-conv2d-backward-fft-f32.sh

$(OUT)/cudnn_conv2d_backward_fft_gpu: tests/cudnn_conv2d_backward_fft_gpu.c $(DNN_HEADERS) include/cuda_runtime_api.h $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_BACKWARD_KERNEL) $(DNN_BACKWARD_FFT_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Wno-deprecated-declarations -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

.PHONY: test-cudnn-backward-fft
test-cudnn-backward-fft: $(OUT)/cudnn_conv2d_backward_fft_gpu
	NVK_CUDNN_BACKWARD_FFT_CUBIN="$(abspath $(DNN_BACKWARD_FFT_KERNEL))" NVK_CUDNN_BACKWARD_CUBIN="$(abspath $(DNN_BACKWARD_KERNEL))" "$(OUT)/cudnn_conv2d_backward_fft_gpu"

$(OUT)/cudnn_derive_filter_regression: $(DNN_TRANSFORM_TENSOR_KERNEL)

$(OUT)/cudnn_folded_conv_backward_data_probe: tests/probes/cudnn_folded_conv_backward_data_probe.c $(DNN_HEADERS) include/cuda_runtime_api.h $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_BACKWARD_KERNEL) $(DNN_TRANSFORM_TENSOR_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Wno-deprecated-declarations -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

.PHONY: test-cudnn-folded-conv-backward
test-cudnn-folded-conv-backward: $(OUT)/cudnn_folded_conv_backward_data_probe
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_BACKWARD_CUBIN="$(abspath $(DNN_BACKWARD_KERNEL))" NVK_CUDNN_BACKWARD_FFT_CUBIN="$(abspath $(DNN_BACKWARD_FFT_KERNEL))" NVK_CUDNN_TRANSFORM_TENSOR_CUBIN="$(abspath $(DNN_TRANSFORM_TENSOR_KERNEL))" "$(OUT)/cudnn_folded_conv_backward_data_probe"

$(OUT)/cudnn_im2col: $(DNN_IM2COL_KERNEL)
$(OUT)/cudnn_spatial_transformer_gpu: $(DNN_SPATIAL_KERNEL)
$(OUT)/cudnn_gnn_agg_simple_cuda: $(DNN_GNN_AGG_KERNEL)
$(OUT)/cudnn_gnn_agg_maxmin_cuda: $(DNN_GNN_AGG_KERNEL)
$(OUT)/cudnn_ctc_gpu_regression: $(DNN_CTC_KERNEL) tests/cudnn_ctc_cpu_oracle.c
$(OUT)/cudnn_causal_conv1d_gpu_regression: $(DNN_CAUSAL_CONV_KERNEL) tests/cudnn_causal_conv1d_cpu_oracle.c
$(OUT)/cudnn_causal_conv1d_nwh_gpu_regression: $(DNN_CAUSAL_CONV_NWH_KERNEL) tests/cudnn_causal_conv1d_nwh_cpu_oracle.c
$(OUT)/cudnn_runtime_error: $(DNN_BATCHNORM_TRAINING_KERNEL)
$(OUT)/cudnn_normalization: $(DNN_BATCHNORM_KERNEL) $(DNN_BATCHNORM_TRAINING_KERNEL)
$(OUT)/cudnn_lrn_reference: CUDNN_TEST_CPPFLAGS = -DNVK_CUDNN_LRN_GPU_TEST -ffp-contract=off
$(OUT)/cudnn_lrn_reference: $(DNN_LRN_KERNEL)

$(OUT)/cudnn_divnorm_cpu_oracle: tests/cudnn_divnorm_cpu_oracle.c | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -ffp-contract=off "$<" $(LDFLAGS) -lm -o "$@"

$(OUT)/cudnn_divnorm_gpu: tests/cudnn_divnorm_gpu.c include/cudnn.h include/cuda_runtime_api.h $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_DIVNORM_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudnn -lcudart $(LDFLAGS) -o "$@"

.PHONY: test-cudnn-divnorm
test-cudnn-divnorm: $(OUT)/cudnn_divnorm_cpu_oracle $(OUT)/cudnn_divnorm_gpu
	"$(OUT)/cudnn_divnorm_cpu_oracle"
	NVK_CUDNN_DIVNORM_CUBIN="$(abspath $(DNN_DIVNORM_KERNEL))" "$(OUT)/cudnn_divnorm_gpu" > "$(OUT)/cudnn_divnorm_gpu.log"
	python3 tests/check-cudnn-divnorm-gpu.py < "$(OUT)/cudnn_divnorm_gpu.log"
$(OUT)/cudnn_reduce: $(DNN_REDUCE_KERNEL)
$(OUT)/cudnn_reduce_half_float: $(DNN_REDUCE_KERNEL)
$(OUT)/cudnn_dropout: CUDNN_TEST_CPPFLAGS = -I.
$(OUT)/cudnn_dropout: $(DNN_DROPOUT_KERNEL)
$(OUT)/cudnn_convolution_bias_activation: $(DNN_KERNEL) $(DNN_ACTIVATION_KERNEL) $(DNN_OP_TENSOR_KERNEL)
$(OUT)/cudnn_graph: tests/cudnn_test_float16.h $(DNN_KERNEL) $(DNN_BACKWARD_KERNEL) $(DNN_CONV3D_KERNEL) $(DNN_BIAS_KERNEL) $(DNN_POINTWISE_KERNEL) $(DNN_BATCHNORM_GRAPH_KERNEL) $(DNN_BATCHNORM_TRAINING_KERNEL) $(DNN_RESAMPLE_KERNEL) $(DNN_RESAMPLE3D_KERNEL)
$(OUT)/cudnn_batchnorm: $(DNN_BATCHNORM_KERNEL) $(DNN_BATCHNORM_TRAINING_KERNEL)
$(OUT)/cudnn_batchnorm_ex: $(DNN_BATCHNORM_TRAINING_KERNEL)
$(OUT)/cudnn_batchnorm_training_mixed_gpu: tests/cudnn_batchnorm_training_mixed_gpu.c tests/cudnn_test_float16.h $(DNN_HEADERS) include/cuda_runtime_api.h $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_BATCHNORM_TRAINING_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudnn_nvk -lcudart_nvk $(LDFLAGS) -o "$@"

$(OUT)/cudnn_batchnorm_rank5_gpu: tests/cudnn_batchnorm_rank5_gpu.c tests/cudnn_test_float16.h $(DNN_HEADERS) include/cuda_runtime_api.h $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_BATCHNORM_TRAINING_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudnn_nvk -lcudart_nvk $(LDFLAGS) -o "$@"

$(OUT)/cudnn_batchnorm_inference_rank5_gpu: tests/cudnn_batchnorm_inference_rank5_gpu.c tests/cudnn_test_float16.h $(DNN_HEADERS) include/cuda_runtime_api.h $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_BATCHNORM_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudnn_nvk -lcudart_nvk $(LDFLAGS) -o "$@"

$(OUT)/cudnn_activation_rank5_gpu: tests/cudnn_activation_rank5_gpu.c tests/cudnn_test_float16.h $(DNN_HEADERS) include/cuda_runtime_api.h $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_ACTIVATION_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudnn_nvk -lcudart_nvk $(LDFLAGS) -o "$@"

$(OUT)/cudnn_transform_tensor_rank5_gpu: tests/cudnn_transform_tensor_rank5_gpu.c tests/cudnn_test_float16.h $(DNN_HEADERS) include/cuda_runtime_api.h $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_TRANSFORM_TENSOR_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudnn_nvk -lcudart_nvk $(LDFLAGS) -o "$@"

$(OUT)/cudnn_batchnorm_inference_mixed_gpu: tests/cudnn_batchnorm_inference_mixed_oracle.h tests/cudnn_test_float16.h
$(OUT)/cudnn_norm: $(DNN_NORM_KERNEL) $(DNN_POINTWISE_KERNEL)
$(OUT)/cudnn_norm_backward: $(DNN_NORM_BACKWARD_KERNEL)

$(OUT)/cudnn_op_tensor: tests/cudnn_op_tensor.c include/cudnn.h include/cuda_runtime_api.h $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_OP_TENSOR_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/cudnn_tensor_utilities: tests/cudnn_tensor_utilities.c tests/cudnn_test_float16.h include/cudnn.h include/cuda_runtime_api.h $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_OP_TENSOR_KERNEL) $(DNN_POINTWISE_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/cudnn_sdpa: tests/cudnn_sdpa.cpp tests/cudnn_test_float16.h $(DNN_HEADERS) include/cuda_runtime_api.h $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib $(DNN_KERNEL) $(DNN_SDPA_KERNEL) $(DNN_SDPA_BACKWARD_KERNEL)
	$(CXX) $(CPPFLAGS) $(CFLAGS) -std=c++17 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudnn -lcudart $(LDFLAGS) -o "$@"

test-cudnn-sdpa: $(OUT)/cudnn_sdpa
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_SDPA_FORWARD_CUBIN="$(abspath $(DNN_SDPA_KERNEL))" NVK_CUDNN_SDPA_BACKWARD_CUBIN="$(abspath $(DNN_SDPA_BACKWARD_KERNEL))" "$(OUT)/cudnn_sdpa"

test-cudnn-sdpa-frontend: $(DNN) $(RUNTIME) $(DNN_SDPA_KERNEL) $(DNN_SDPA_BACKWARD_KERNEL) tests/cudnn_sdpa.cpp tests/cudnn_test_float16.h $(DNN_HEADERS)
	$(CXX) $(CPPFLAGS) $(CFLAGS) -std=c++17 $(WARNINGS) -DNVK_TEST_FRONTEND $(CUDNN_FRONTEND_CPPFLAGS) tests/cudnn_sdpa.cpp \
	    $(LOCAL_LINK) -lcudnn_nvk -lcudart_nvk $(LDFLAGS) -o "$(OUT)/cudnn_sdpa_frontend"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_SDPA_FORWARD_CUBIN="$(abspath $(DNN_SDPA_KERNEL))" NVK_CUDNN_SDPA_BACKWARD_CUBIN="$(abspath $(DNN_SDPA_BACKWARD_KERNEL))" "$(OUT)/cudnn_sdpa_frontend"

$(OUT)/runtime_vector_add: runtime_vector_add.cpp cubin_elf.h $(OUT)/libcudart.dylib
	$(CXX) $(CPPFLAGS) $(CFLAGS) -std=c++17 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart $(LDFLAGS) -o "$@"

$(OUT)/cuda_graph_kernel_node_params_runtime_gpu: tests/cuda_graph_kernel_node_params_runtime_gpu.cpp include/cuda_runtime_api.h $(OUT)/libcudart.dylib $(KERNEL)
	$(CXX) $(CPPFLAGS) $(CFLAGS) -std=c++17 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart_nvk $(LDFLAGS) -o "$@"

test-graph-runtime-kernel-node-params-gpu: $(OUT)/cuda_graph_kernel_node_params_runtime_gpu
	"$(OUT)/cuda_graph_kernel_node_params_runtime_gpu" "$(abspath $(KERNEL))"

$(OUT)/occupancy_kernel.o: tests/occupancy_kernel.cu tests/clang_host_compat.h $(CLANG_HOST_FATBIN) include/cuda.h include/cuda_runtime.h include/cuda_runtime_api.h cuda_subset.h | $(OUT)
	$(CXX) $(CPPFLAGS) $(CFLAGS) $(WARNINGS) -x cuda --cuda-host-only --cuda-gpu-arch=sm_86 \
	    -nocudainc -nocudalib -Iinclude -I. -include tests/clang_host_compat.h \
	    -Xclang -fcuda-include-gpubinary -Xclang "$(CLANG_HOST_FATBIN)" \
	    -c "$<" -o "$@"

$(OUT)/occupancy: tests/occupancy.cpp $(OUT)/occupancy_kernel.o $(RUNTIME) $(LIB)
	$(CXX) $(CPPFLAGS) $(CFLAGS) $(WARNINGS) -std=c++17 -Iinclude "$<" \
	    $(OUT)/occupancy_kernel.o $(LOCAL_LINK) -lcudart_nvk $(LDFLAGS) -o "$@"

OFFICIAL_CUDA_RUNTIME_INCLUDE ?= build/official-headers/nvidia-cuda-runtime-cu12-12.9.79/nvidia/cuda_runtime/include
OFFICIAL_CUDA_CRT_INCLUDE ?= build/official-headers/nvidia-cuda-nvcc-cu12-12.9.86/nvidia/cuda_nvcc/include
OFFICIAL_CUSPARSE_INCLUDE ?= build/official-headers/cusparse-12.5.10.65
CUDA_TOOLKIT_INCLUDE ?= $(OFFICIAL_CUDA_RUNTIME_INCLUDE)
CUDA_LLVM_TOOLCHAIN_BIN ?= $(HOME)/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin
PTXJIT ?= $(abspath $(OUT)/ptxjit)
LLC ?= $(CUDA_LLVM_TOOLCHAIN_BIN)/llc

OFFICIAL_CUSOLVER_INCLUDE ?= build/official-headers/cusolver-12.9.2/include
OFFICIAL_CUBLAS_INCLUDE ?= build/official-headers/nvidia-cublas-cu12-12.9.1.4/nvidia/cublas
OFFICIAL_CUDA_CCCL_INCLUDE ?= build/official-headers/cudnn/cccl-12.9.27/usr/local/cuda-12.9/targets/x86_64-linux/include
OFFICIAL_CUDA_AUX_INCLUDE ?= build/official-headers/cudnn/cuda-12.9.79/usr/local/cuda-12.9/targets/x86_64-linux/include
test-cusolver-eigen: $(OUT)/cusolver_eigen_gpu
	NVK_CUSOLVER_EIGEN_CUBIN="$(abspath $(SOLVER_EIGEN_KERNEL))" "$(OUT)/cusolver_eigen_gpu"

test-cusolver-syevj: $(OUT)/cusolver_syevj_gpu
	NVK_CUSOLVER_EIGEN_CUBIN="$(abspath $(SOLVER_EIGEN_KERNEL))" "$(OUT)/cusolver_syevj_gpu"

test-cusolver-eigen-static: $(OUT)/ptxjit
	PTXJIT="$(abspath $(OUT)/ptxjit)" NVJITLINK="$(NVK_CUDA_NVJITLINK)" \
	    ./tests/run_cusolver_eigen_static_fixtures.sh \
	    "$(OFFICIAL_CUSOLVER_INCLUDE)" "$(OFFICIAL_CUBLAS_INCLUDE)" \
	    "$(OFFICIAL_CUDA_RUNTIME_INCLUDE)" "$(OFFICIAL_CUDA_RUNTIME_INCLUDE)" \
	    "$(OFFICIAL_CUDA_CRT_INCLUDE)" "$(OFFICIAL_CUDA_CCCL_INCLUDE)"

test-cusolver-complex-gesvd: $(OUT)/cusolver_complex_gesvd_gpu
	NVK_CUSOLVER_COMPLEX_GESVD_CUBIN="$(abspath $(SOLVER_COMPLEX_GESVD_KERNEL))" \
	    "$(OUT)/cusolver_complex_gesvd_gpu"

test-cusolver-complex-gesvd-static: $(SOLVER_COMPLEX_GESVD_KERNEL)
	./tests/run_cusolver_complex_gesvd_static_fixtures.sh \
	    "$(OFFICIAL_CUSOLVER_INCLUDE)" "$(OFFICIAL_CUBLAS_INCLUDE)" \
	    "$(OFFICIAL_CUDA_RUNTIME_INCLUDE)" "$(OFFICIAL_CUDA_CRT_INCLUDE)" \
	    "$(OFFICIAL_CUDA_CCCL_INCLUDE)" "$(OFFICIAL_CUDA_AUX_INCLUDE)"

test-cusolver-gesvd-static: $(SOLVER_GESVD_KERNEL)
	./tests/run_cusolver_gesvd_static_fixtures.sh \
	    "$(OFFICIAL_CUSOLVER_INCLUDE)" "$(OFFICIAL_CUBLAS_INCLUDE)" \
	    "$(OFFICIAL_CUDA_RUNTIME_INCLUDE)" "$(OFFICIAL_CUDA_RUNTIME_INCLUDE)" \
	    "$(OFFICIAL_CUDA_CRT_INCLUDE)" "$(OFFICIAL_CUDA_CCCL_INCLUDE)" \
	    "$(OFFICIAL_CUDA_AUX_INCLUDE)"

test-cusolver-gesvda: $(OUT)/cusolver_gesvda_gpu
	NVK_CUSOLVER_GESVDA_CUBIN="$(abspath $(SOLVER_GESVDA_KERNEL))" "$(OUT)/cusolver_gesvda_gpu"

OFFICIAL_CUDA_TOOLKIT_INCLUDE ?= build/official-headers/cudnn/cuda-12.9.79/usr/local/cuda-12.9/targets/x86_64-linux/include
test-cusolver-gesvda-static: $(OUT)/ptxjit
	PTXJIT="$(abspath $(OUT)/ptxjit)" NVJITLINK="$(NVK_CUDA_NVJITLINK)" \
	    ./tests/run_cusolver_gesvda_static_fixtures.sh \
	    "$(OFFICIAL_CUSOLVER_INCLUDE)" "$(OFFICIAL_CUBLAS_INCLUDE)/include" \
	    "$(OFFICIAL_CUDA_RUNTIME_INCLUDE)" "$(OFFICIAL_CUDA_TOOLKIT_INCLUDE)" \
	    "$(OFFICIAL_CUDA_CRT_INCLUDE)" "$(OFFICIAL_CUDA_CCCL_INCLUDE)"

test-cusolver-gesvdj: $(OUT)/cusolver_gesvdj_gpu
	NVK_CUSOLVER_GESVDJ_CUBIN="$(abspath $(SOLVER_GESVDJ_KERNEL))" "$(OUT)/cusolver_gesvdj_gpu"

test-cusolver-gesvdj-static: $(OUT)/ptxjit
	PTXJIT="$(abspath $(OUT)/ptxjit)" NVJITLINK="$(NVK_CUDA_NVJITLINK)" \
	    ./tests/run_cusolver_gesvdj_static_fixtures.sh \
	    "$(OFFICIAL_CUSOLVER_INCLUDE)" "$(OFFICIAL_CUBLAS_INCLUDE)" \
	    "$(OFFICIAL_CUDA_RUNTIME_INCLUDE)" "$(OFFICIAL_CUDA_TOOLKIT_INCLUDE)" \
	    "$(OFFICIAL_CUDA_CRT_INCLUDE)" "$(OFFICIAL_CUDA_CCCL_INCLUDE)"

test-occupancy-oracle: $(OUT)/occupancy_kernel.o $(RUNTIME) $(LIB)
	@test -f "$(OFFICIAL_CUDA_RUNTIME_INCLUDE)/cuda_occupancy.h" || \
	    { echo 'set OFFICIAL_CUDA_RUNTIME_INCLUDE to the official CUDA 12.9 Runtime include directory' >&2; exit 1; }
	@test -f "$(OFFICIAL_CUDA_CRT_INCLUDE)/crt/host_defines.h" || \
	    { echo 'set OFFICIAL_CUDA_CRT_INCLUDE to the official CUDA CRT include directory' >&2; exit 1; }
	$(CXX) $(CPPFLAGS) $(CFLAGS) $(WARNINGS) -std=c++17 -Iinclude \
	    -DNVK_OCCUPANCY_ORACLE -I"$(OFFICIAL_CUDA_RUNTIME_INCLUDE)" \
	    -I"$(OFFICIAL_CUDA_CRT_INCLUDE)" \
	    tests/occupancy.cpp $(OUT)/occupancy_kernel.o $(LOCAL_LINK) -lcudart_nvk \
	    $(LDFLAGS) -o "$(OUT)/occupancy_oracle"
	"$(OUT)/occupancy_oracle"

test-cusparse-bsrsv2: $(OUT)/cusparse_bsrsv2_gpu $(OUT)/cusparse_bsrsv2_complex_gpu $(OUT)/cusparse_bsrsv2_oracle_test
	"$(OUT)/cusparse_bsrsv2_oracle_test"
	NVK_CUSPARSE_BSRSV2_CUBIN="$(abspath $(SPARSE_BSRSV2_KERNEL))" "$(OUT)/cusparse_bsrsv2_gpu"
	NVK_CUSPARSE_BSRSV2_COMPLEX_CUBIN="$(abspath $(SPARSE_BSRSV2_COMPLEX_KERNEL))" "$(OUT)/cusparse_bsrsv2_complex_gpu"

test-cusparse-host-threads:
	CC="$(CC)" sh tests/run_cusparse_api_thread_cpu.sh
	sh tests/run_cusparse_legacy_descriptor_cpu.sh

$(OUT)/cusparse_bsrsm2_gpu: tests/cusparse_bsrsm2_gpu.c tests/cusparse_test_util.h include/cusparse.h $(OUT)/libcusparse.dylib $(OUT)/libcudart.dylib $(SPARSE_BSRSM2_KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcusparse -lcudart $(LDFLAGS) -o "$@"

.PHONY: test-cusparse-bsrsm2
test-cusparse-bsrsm2: $(OUT)/cusparse_bsrsm2_gpu
	python3 tests/cusparse_bsrsm2_oracle.py
	NVK_CUSPARSE_BSRSM2_CUBIN="$(abspath $(SPARSE_BSRSM2_KERNEL))" \
	    "$(OUT)/cusparse_bsrsm2_gpu"

test-cusparse-bsrsv2-static: $(OUT)/ptxjit
	OFFICIAL_CUSPARSE_INCLUDE="$(abspath $(OFFICIAL_CUSPARSE_INCLUDE))" \
	CUDA_TOOLKIT_INCLUDE="$(abspath $(CUDA_TOOLKIT_INCLUDE))" \
	CUDA_LLVM_TOOLCHAIN_BIN="$(CUDA_LLVM_TOOLCHAIN_BIN)" \
	PTXJIT="$(PTXJIT)" NVJITLINK="$(NVJITLINK)" LLC="$(LLC)" \
	    ./tests/run_cusparse_bsrsv2_static_fixtures.sh "$(OUT)/cusparse-bsrsv2-static"

test-cusparse-bsrsm2-static:
	@test -f "$(OFFICIAL_CUSPARSE_INCLUDE)/cusparse.h" || \
	    { echo 'set OFFICIAL_CUSPARSE_INCLUDE to the CUDA 12.9 cuSPARSE headers' >&2; exit 1; }
	@test -f "$(OFFICIAL_CUDA_RUNTIME_INCLUDE)/cuda_runtime_api.h" || \
	    { echo 'set OFFICIAL_CUDA_RUNTIME_INCLUDE to the CUDA 12.9 runtime headers' >&2; exit 1; }
	$(CC) $(CFLAGS) $(WARNINGS) -Wno-deprecated-declarations -std=c11 \
	    -I"$(OFFICIAL_CUSPARSE_INCLUDE)" \
	    -I"$(OFFICIAL_CUDA_RUNTIME_INCLUDE)" \
	    -I"$(OFFICIAL_CUDA_CRT_INCLUDE)" \
	    -fsyntax-only tests/cusparse_bsrsm2_official_abi.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARNINGS) -Wno-deprecated-declarations -std=c11 -DNVK_CUSPARSE_BSRSM2_LOCAL_HEADERS \
	    -Iinclude -fsyntax-only tests/cusparse_bsrsm2_official_abi.c
	python3 tests/cusparse_bsrsm2_oracle.py

$(CLANG_HOST_STUB) $(OUT)/stream_events.o $(OUT)/async_memory.o: $(OUT)/%.o: tests/%.cu tests/clang_host_compat.h $(CLANG_HOST_FATBIN) include/cuda.h include/cuda_runtime.h include/cuda_runtime_api.h cuda_subset.h | $(OUT)
	$(CXX) $(CPPFLAGS) $(CFLAGS) $(WARNINGS) -x cuda --cuda-host-only --cuda-gpu-arch=sm_86 \
	    -nocudainc -nocudalib -Iinclude -I. -include tests/clang_host_compat.h \
	    -Xclang -fcuda-include-gpubinary -Xclang "$(CLANG_HOST_FATBIN)" \
	    -c "$<" -o "$@"

$(CLANG_HOST_TEST): $(CLANG_HOST_STUB) $(RUNTIME) $(LIB)
	$(CXX) "$<" $(LOCAL_LINK) -lcudart_nvk $(LDFLAGS) -o "$@"

$(OUT)/stream_events $(OUT)/async_memory: $(OUT)/%: $(OUT)/%.o $(RUNTIME) $(LIB)
	$(CXX) "$<" $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(OUT)/memory_pools $(OUT)/graph_memory: $(OUT)/%: tests/%.c cuda_subset.h include/cuda_runtime_api.h $(RUNTIME) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(OUT)/device_reset: tests/device_reset.c include/cuda_runtime_api.h cuda_subset.h $(RUNTIME) $(LIB) $(KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(OUT)/library_streams: tests/library_streams.c include/cublas_v2.h include/library_types.h include/cudnn.h include/cuda_runtime_api.h $(OUT)/libcudart.dylib $(OUT)/libcublas.dylib $(OUT)/libcudnn.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcublas -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/ptxjit: kernels/ptxjit.c cubin_elf.h $(ELF_HOST) $(ELF_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I../dlss kernels/ptxjit.c $(ELF_HOST) -liconv $(LDFLAGS) -o "$@"

$(OUT)/make_nvfatbin: tests/make_nvfatbin.c cubin_elf.h $(ELF_HOST) $(ELF_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I../dlss -std=gnu11 $(WARNINGS) \
	    tests/make_nvfatbin.c $(ELF_HOST) -liconv -pthread $(LDFLAGS) -o "$@"

$(OUT)/make_module_fatbin: tests/make_module_fatbin.c $(ELF_HOST) $(ELF_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -I../dlss \
	    tests/make_module_fatbin.c $(ELF_HOST) -liconv -pthread $(LDFLAGS) -o "$@"

$(OUT)/module_fatbin_gpu $(OUT)/cuda_jit_flags_gpu $(OUT)/driver_link_max_registers_gpu $(OUT)/cuda_graph_memset_nodes: $(OUT)/%: tests/%.c include/cuda.h include/cuda_runtime_api.h $(RUNTIME) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(OUT)/cuda_graph_host_nodes_gpu: tests/cuda_graph_host_nodes_gpu.c include/cuda.h include/cuda_runtime_api.h $(RUNTIME) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

test-graph-host-nodes-gpu: $(OUT)/cuda_graph_host_nodes_gpu
	"$(OUT)/cuda_graph_host_nodes_gpu"

test-graph-host-nodes-official-abi:
	@test -f "$(OFFICIAL_CUDA_12_9_INCLUDE)/cuda_runtime_api.h" && \
	    test -f "$(OFFICIAL_CUDA_12_9_INCLUDE)/cuda.h" || \
	    { echo "Set OFFICIAL_CUDA_12_9_INCLUDE to the CUDA 12.9 include directory" >&2; exit 2; }
	$(CC) $(CPPFLAGS) -std=c11 $(WARNINGS) -fsyntax-only -Iinclude tests/cuda_graph_host_nodes_gpu.c
	$(CC) $(CPPFLAGS) -std=c11 $(WARNINGS) -fsyntax-only \
	    -isystem "$(OFFICIAL_CUDA_12_9_INCLUDE)" \
	    -isystem "$(OFFICIAL_CUDA_12_9_NVCC_INCLUDE)" \
	    -isystem "$(OFFICIAL_CUDA_12_9_CCCL_INCLUDE)" \
	    tests/cuda_graph_host_nodes_gpu.c

.PHONY: test-ptx-jit-flags
test-ptx-jit-flags: $(OUT)/ptxjit $(OUT)/cuda_jit_flags_gpu $(OUT)/driver_link_max_registers_gpu
	NVK_CUDA_NVJITLINK="$(NVK_CUDA_NVJITLINK)" "$(OUT)/cuda_jit_flags_gpu" kernels/vector_add.ptx
	NVK_CUDA_NVJITLINK="$(NVK_CUDA_NVJITLINK)" "$(OUT)/cuda_jit_flags_gpu" kernels/vector_add.ptx --runtime-file
	NVK_CUDA_NVJITLINK="$(NVK_CUDA_NVJITLINK)" "$(OUT)/driver_link_max_registers_gpu"

$(OUT)/driver_library $(OUT)/driver_module_introspection: $(OUT)/%: tests/%.c include/cuda.h cuda_subset.h $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcuda_nvk $(LDFLAGS) -o "$@"

$(OUT)/runtime_library: tests/runtime_library.c include/cuda_runtime_api.h $(RUNTIME) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

probe: $(VECTOR)
	"$(VECTOR)" --probe

.PHONY: test-init-coordinator-host
test-init-coordinator-host:
	CC="$(CC)" sh tests/run_init_coordinator_host.sh

test-context-thread-state-host:
	CC="$(CC)" sh tests/run_context_thread_state_host.sh

test-stream-metadata-host:
	CC="$(CC)" sh tests/run_stream_metadata_cpu.sh

$(OUT)/stream_capture_dependencies_cpu: tests/stream_capture_dependencies_cpu.c stream_capture_dependencies_internal.h cuda_subset.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -I. "$<" $(LDFLAGS) -o "$@"

$(OUT)/stream_capture_to_graph_cpu: tests/stream_capture_to_graph_cpu.c stream_capture_dependencies_internal.h cuda_subset.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -I. "$<" $(LDFLAGS) -o "$@"

$(OUT)/stream_capture_dependencies_resolver: tests/stream_capture_dependencies_resolver.c cuda_subset.h include/cuda_runtime_api.h $(RUNTIME) $(LIB) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -I. "$<" \
	    $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

test-stream-capture-dependencies-host: $(OUT)/stream_capture_dependencies_cpu $(OUT)/stream_capture_to_graph_cpu $(OUT)/stream_capture_dependencies_resolver
	"$(OUT)/stream_capture_dependencies_cpu"
	"$(OUT)/stream_capture_to_graph_cpu"
	"$(OUT)/stream_capture_dependencies_resolver"
	$(CC) $(CPPFLAGS) -std=c11 $(WARNINGS) -I. -fsyntax-only tests/stream_capture_dependencies_subset_abi.c
	$(CC) $(CPPFLAGS) -std=c11 $(WARNINGS) -I. -fsyntax-only \
	    -DCUDA_API_PER_THREAD_DEFAULT_STREAM tests/stream_capture_dependencies_subset_abi.c

test-stream-capture-dependencies-abi:
	@test -f "$(OFFICIAL_CUDA_12_9_INCLUDE)/cuda.h" && \
	    test -f "$(OFFICIAL_CUDA_12_9_NVCC_INCLUDE)/crt/host_defines.h" && \
	    test -f "$(OFFICIAL_CUDA_12_9_CCCL_INCLUDE)/cuda/__cccl_config" || \
	    { echo "Set OFFICIAL_CUDA_12_9_INCLUDE, OFFICIAL_CUDA_12_9_NVCC_INCLUDE and OFFICIAL_CUDA_12_9_CCCL_INCLUDE to the CUDA 12.9 headers"; exit 2; }
	$(CC) $(CPPFLAGS) -std=c11 $(WARNINGS) -fsyntax-only \
	    -isystem "$(OFFICIAL_CUDA_12_9_INCLUDE)" -isystem "$(OFFICIAL_CUDA_12_9_NVCC_INCLUDE)" -isystem "$(OFFICIAL_CUDA_12_9_CCCL_INCLUDE)" \
	    tests/stream_capture_dependencies_official_abi.c
	$(CC) $(CPPFLAGS) -std=c11 $(WARNINGS) -fsyntax-only -D__CUDA_API_PER_THREAD_DEFAULT_STREAM \
	    -isystem "$(OFFICIAL_CUDA_12_9_INCLUDE)" -isystem "$(OFFICIAL_CUDA_12_9_NVCC_INCLUDE)" -isystem "$(OFFICIAL_CUDA_12_9_CCCL_INCLUDE)" \
	    tests/stream_capture_dependencies_official_abi.c
	$(CC) $(CPPFLAGS) -std=c11 $(WARNINGS) -fsyntax-only \
	    -isystem "$(OFFICIAL_CUDA_12_9_INCLUDE)" -isystem "$(OFFICIAL_CUDA_12_9_NVCC_INCLUDE)" -isystem "$(OFFICIAL_CUDA_12_9_CCCL_INCLUDE)" \
	    tests/stream_capture_to_graph_rtx.c
	$(CC) $(CPPFLAGS) -std=c11 $(WARNINGS) -fsyntax-only -D__CUDA_API_PER_THREAD_DEFAULT_STREAM \
	    -isystem "$(OFFICIAL_CUDA_12_9_INCLUDE)" -isystem "$(OFFICIAL_CUDA_12_9_NVCC_INCLUDE)" -isystem "$(OFFICIAL_CUDA_12_9_CCCL_INCLUDE)" \
	    tests/stream_capture_to_graph_rtx.c

$(OUT)/stream_capture_to_graph_rtx: tests/stream_capture_to_graph_rtx.c include/cuda.h include/cuda_runtime_api.h $(RUNTIME) $(LIB) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

.PHONY: build-stream-capture-to-graph-rtx
build-stream-capture-to-graph-rtx: $(OUT)/stream_capture_to_graph_rtx

test-backend-fence-wait-host:
	CC="$(CC)" VULKAN_HEADERS="$(VULKAN_HEADERS)" sh tests/run_backend_fence_wait_host.sh

test: all $(OUT)/cubin_elf_test $(OUT)/cublaslt_overlap test-init-coordinator-host test-context-thread-state-host test-backend-fence-wait-host test-cufft-thread-safety-host
test: test-cusolver-host-registry-threads test-cusparse-host-threads test-cublaslt-registry-host test-cublas-threading-host
test: test-stream-metadata-host test-stream-capture-dependencies-host test-cufft-rank3-cpu test-cufft-rank3-real-cpu test-cufft-rank3-real64-cpu test-cufft-rank3-real64-abi
test: test-graph-user-object-host test-graph-add-kernel-runtime-host test-graph-runtime-kernel-node-params-host
test: test-calibrated-clock-cpu test-kernel-trace-queue-cpu test-trace-correlation-public-launch-cpu
	"$(OUT)/device_reset" "$(KERNEL)"
	"$(OUT)/driver_proc_address" "$(KERNEL)"
	"$(OUT)/stream_capture_to_graph_rtx" "$(KERNEL)"
	"$(OUT)/stream_metadata_identity_gpu"
	"$(OUT)/stream_metadata_identity_gpu_ptds"
	"$(OUT)/driver_library" "$(KERNEL)" --lazy
	"$(OUT)/driver_module_introspection" "$(KERNEL)"
	"$(OUT)/driver_library" "$(KERNEL)" --eager --file
	"$(OUT)/runtime_library" "$(KERNEL)" --set-attribute
	"$(OUT)/cuda_profiler_control"
	"$(OUT)/cuda_device_discovery_threads"
	"$(OUT)/cuda_host_function" "$(KERNEL)"
	"$(OUT)/cuda_multihost_graph"
	"$(OUT)/driver_copy3d"
	"$(OUT)/driver_copy3d_ptds"
	"$(OUT)/driver_copy2d"
	"$(OUT)/driver_copy2d_ptds"
	"$(OUT)/driver_vmm" "$(KERNEL)"
	"$(OUT)/runtime_graph_dependencies" "$(KERNEL)"
	"$(OUT)/graph_dot" "$(KERNEL)"
	"$(OUT)/device_va_guard"
	"$(OUT)/device_max_allocation_size"
	python3 -B tests/verify_host_entries_test.py
	"$(OUT)/pitched_copy"
	"$(OUT)/pitched_copy3d"
	"$(OUT)/pitched_copy3d_ptds"
	"$(OUT)/pitched_memset"
	"$(OUT)/pitched_memset_ptds"
	"$(OUT)/driver_memset_16_32"
	"$(OUT)/driver_memset_16_32_ptds"
	"$(OUT)/cuda_graph_memset_nodes"
	"$(OUT)/pitched_alloc"
	"$(OUT)/device_flags"
	"$(OUT)/device_pci"
	"$(OUT)/device_attributes"
	"$(OUT)/default_stream_handles"
	"$(OUT)/host_register" "$(KERNEL)"
	"$(OUT)/runtime_capabilities"
	"$(OUT)/occupancy"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" "$(OUT)/blas_handle"
	"$(OUT)/cublaslt_overlap"
	"$(OUT)/cubin_elf_test"
	"$(VECTOR)" "$(KERNEL)"
	"$(OUT)/function_resources" "$(KERNEL)"
	"$(VECTOR)" --memory "$(KERNEL)"
	"$(VECTOR)" --memory kernels/vector_add.sm_86.nvfatbin
	"$(GEMM)" "$(BLAS_KERNEL)"
	"$(OUT)/runtime_vector_add" "$(KERNEL)"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" "$(OUT)/runtime_matmul"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" "$(OUT)/gemm_ex"
	NVK_CUBLAS_GEMM_DOUBLE_CUBIN="$(abspath $(BLAS_GEMM_DOUBLE_KERNEL))" "$(OUT)/cublas_dgemm_double_gpu"
	NVK_CUBLAS_GEMM_COMPLEX_CUBIN="$(abspath $(BLAS_GEMM_COMPLEX_KERNEL))" "$(OUT)/cublas_complex_gemm_gpu"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUBLAS_GEMM_BATCHED_EX_CUBIN="$(abspath $(BLAS_BATCHED_KERNEL))" "$(OUT)/cublas_gemm_batched_ex"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUBLAS_STRSM_BATCHED_CUBIN="$(abspath $(BLAS_STRSM_BATCHED_KERNEL))" "$(OUT)/cublas_strsm_batched"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUBLAS_VECTORS_CUBIN="$(abspath $(BLAS_VECTORS_KERNEL))" "$(OUT)/cublas_vectors"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUBLAS_VECTORS_DOUBLE_CUBIN="$(abspath $(BLAS_VECTORS_DOUBLE_KERNEL))" "$(OUT)/cublas_vectors_double"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUBLAS_REDUCTIONS_CUBIN="$(abspath $(BLAS_REDUCTIONS_KERNEL))" "$(OUT)/cublas_reductions"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUBLAS_REDUCTIONS_DOUBLE_CUBIN="$(abspath $(BLAS_REDUCTIONS_DOUBLE_KERNEL))" "$(OUT)/cublas_reductions_double"
	"$(OUT)/cublas_complex_dot_gpu"
	"$(OUT)/cublas_complex_gemv_gpu"
	"$(OUT)/cublas_gemv_strided_batched_gpu"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUBLAS_GEQRF_BATCHED_CUBIN="$(abspath $(BLAS_GEQRF_BATCHED_KERNEL))" "$(OUT)/cublas_geqrf_batched_gpu"
	NVK_CUBLAS_GELS_BATCHED_CUBIN="$(abspath $(BLAS_GELS_BATCHED_KERNEL))" "$(OUT)/cublas_gels_batched_gpu"
	NVK_CUBLAS_TRSM_TYPED_CUBIN="$(abspath kernels/cublas/trsm_typed.sm_86.cubin)" "$(OUT)/cublas_trsm_typed_gpu"
	NVK_CUBLAS_LU_BATCHED_CUBIN="$(abspath kernels/cublas/lu_batched.sm_86.cubin)" "$(OUT)/cublas_lu_batched_gpu"
	NVK_CUBLASLT_GEMM_CUBIN="$(abspath $(BLASLT_KERNEL))" "$(OUT)/cublaslt_matmul"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" "$(OUT)/cudnn_forward"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_SOFTMAX_CUBIN="$(abspath $(DNN_SOFTMAX_KERNEL))" "$(OUT)/cudnn_softmax"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_ACTIVATION_CUBIN="$(abspath $(DNN_ACTIVATION_KERNEL))" "$(OUT)/cudnn_activation"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_BATCHNORM_CUBIN="$(abspath $(DNN_BATCHNORM_KERNEL))" NVK_CUDNN_BATCHNORM_TRAINING_CUBIN="$(abspath $(DNN_BATCHNORM_TRAINING_KERNEL))" "$(OUT)/cudnn_batchnorm"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_BATCHNORM_TRAINING_CUBIN="$(abspath $(DNN_BATCHNORM_TRAINING_KERNEL))" "$(OUT)/cudnn_batchnorm_ex"
	NVK_CUDNN_BATCHNORM_TRAINING_CUBIN="$(abspath $(DNN_BATCHNORM_TRAINING_KERNEL))" "$(OUT)/cudnn_batchnorm_training_mixed_gpu"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_BATCHNORM_TRAINING_CUBIN="$(abspath $(DNN_BATCHNORM_TRAINING_KERNEL))" "$(OUT)/cudnn_batchnorm_rank5_gpu"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_BATCHNORM_CUBIN="$(abspath $(DNN_BATCHNORM_KERNEL))" "$(OUT)/cudnn_batchnorm_inference_rank5_gpu"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_ACTIVATION_CUBIN="$(abspath $(DNN_ACTIVATION_KERNEL))" "$(OUT)/cudnn_activation_rank5_gpu"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_TRANSFORM_TENSOR_CUBIN="$(abspath $(DNN_TRANSFORM_TENSOR_KERNEL))" "$(OUT)/cudnn_transform_tensor_rank5_gpu"
	NVK_CUDNN_BATCHNORM_CUBIN="$(abspath $(DNN_BATCHNORM_KERNEL))" "$(OUT)/cudnn_batchnorm_inference_mixed_gpu"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_POOLING_CUBIN="$(abspath $(DNN_POOLING_KERNEL))" NVK_CUDNN_RESAMPLE_CUBIN="$(abspath $(DNN_RESAMPLE_KERNEL))" "$(OUT)/cudnn_pooling"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_BACKWARD_CUBIN="$(abspath $(DNN_BACKWARD_KERNEL))" "$(OUT)/cudnn_backward"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_OP_TENSOR_CUBIN="$(abspath $(DNN_OP_TENSOR_KERNEL))" "$(OUT)/cudnn_op_tensor"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_OP_TENSOR_CUBIN="$(abspath $(DNN_OP_TENSOR_KERNEL))" "$(OUT)/cudnn_tensor_utilities"
	"$(OUT)/cudnn_metadata"
	"$(OUT)/cudnn_rnn_descriptor"
	NVK_CUDNN_POINTWISE_CUBIN="$(abspath $(DNN_POINTWISE_KERNEL))" "$(OUT)/cudnn_graph_cuda"
	"$(OUT)/cuda_graph_clone" "$(KERNEL)"
	"$(OUT)/cuda_graph_child" "$(KERNEL)"
	"$(OUT)/cuda_graph_mutation"
	"$(OUT)/cuda_graph_node_set_params"
	"$(OUT)/cuda_graph_exec_kernel_params" "$(KERNEL)" kernels/legacy_argument_sizes.sm_86.cubin
	"$(OUT)/cuda_graph_kernel_node_params_gpu" "$(KERNEL)"
	"$(OUT)/cuda_graph_kernel_node_params_runtime_gpu" "$(abspath $(KERNEL))"
	"$(OUT)/cuda_graph_exec_event_setters"
	"$(OUT)/cuda_graph_node_enabled" "$(KERNEL)"
	NVK_CUDNN_RNN_LSTM_F32_CUBIN="$(abspath $(DNN_RNN_LSTM_KERNEL))" "$(OUT)/cudnn_rnn_lstm_f32_cuda"
	NVK_CUDNN_RNN_TANH_F32_CUBIN="$(abspath $(DNN_RNN_TANH_KERNEL))" "$(OUT)/cudnn_rnn_tanh_f32_cuda"
	NVK_CUDNN_RNN_TANH_F32_CUBIN="$(abspath $(DNN_RNN_TANH_KERNEL))" "$(OUT)/cudnn_rnn_tanh_training_f32_cuda"
	NVK_CUDNN_RNN_LSTM_F32_CUBIN="$(abspath $(DNN_RNN_LSTM_KERNEL))" NVK_CUDNN_RNN_LSTM_BACKWARD_F32_CUBIN="$(abspath $(DNN_RNN_LSTM_BACKWARD_KERNEL))" "$(OUT)/cudnn_rnn_lstm_training_f32_cuda"
	"$(OUT)/cudnn_reorder_filter_gpu"
	NVK_CUDNN_SPATIAL_TRANSFORMER_CUBIN="$(abspath $(DNN_SPATIAL_KERNEL))" "$(OUT)/cudnn_spatial_transformer_gpu"
	NVK_CUDNN_GNN_AGG_SIMPLE_CUBIN="$(abspath $(DNN_GNN_AGG_KERNEL))" "$(OUT)/cudnn_gnn_agg_simple_cuda"
	NVK_CUDNN_GNN_AGG_SIMPLE_CUBIN="$(abspath $(DNN_GNN_AGG_KERNEL))" "$(OUT)/cudnn_gnn_agg_maxmin_cuda"
	NVK_CUDNN_GNN_MHA_GAT_CUBIN="$(abspath $(DNN_GNN_GAT_KERNEL))" "$(OUT)/cudnn_gnn_mha_gat_cuda"
	"$(OUT)/cudnn_gnn_mha_gat_backward_cuda"
	NVK_CUDNN_GNN_MHA_GAT_V2_CUBIN="$(abspath $(DNN_GNN_GAT_V2_KERNEL))" "$(OUT)/cudnn_gnn_mha_gat_v2_cuda"
	NVK_CUDNN_GNN_MHA_GAT_V2_CUBIN="$(abspath $(DNN_GNN_GAT_V2_KERNEL))" NVK_CUDNN_GNN_MHA_GAT_V2_BWD_CUBIN="$(abspath $(DNN_GNN_GAT_V2_BACKWARD_KERNEL))" "$(OUT)/cudnn_gnn_mha_gat_v2_backward_cuda"
	NVK_CUDNN_ATTN_F32_CUBIN="$(abspath $(DNN_ATTN_KERNEL))" "$(OUT)/cudnn_attn_f32_gpu_regression"
	NVK_CUDNN_ATTN_F32_CUBIN="$(abspath $(DNN_ATTN_KERNEL))" NVK_CUDNN_MHA_TRAINING_F32_CUBIN="$(abspath $(DNN_ATTN_TRAINING_KERNEL))" "$(OUT)/cudnn_mha_training_f32_gpu_regression"
	NVK_CUDNN_ATTN_F32_CUBIN="$(abspath $(DNN_ATTN_KERNEL))" NVK_CUDNN_MHA_TRAINING_F32_CUBIN="$(abspath $(DNN_ATTN_TRAINING_KERNEL))" "$(OUT)/cudnn_mha_training_projected_f32_gpu_regression"
	NVK_CUDNN_B2B_CAUSAL_CONV1D_CUBIN="$(abspath $(DNN_B2B_CAUSAL_KERNEL))" "$(OUT)/cudnn_b2b_causal_conv1d_gpu"
	NVK_CUDNN_FFT_CAUSAL_CONV1D_CUBIN="$(abspath $(DNN_FFT_CAUSAL_KERNEL))" NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$(OUT)/cudnn_fft_causal_conv1d_gpu"
	NVK_CUDNN_FFT_CAUSAL_CONV1D_BWD_CUBIN="$(abspath $(DNN_FFT_CAUSAL_BWD_KERNEL))" NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$(OUT)/cudnn_fft_causal_conv1d_backward_gpu"
	"$(OUT)/cudnn_longfft_causal_conv1d_size_query"
	NVK_CUDNN_LONGFFT_CAUSAL_CONV1D_CUBIN="$(abspath $(DNN_LONGFFT_CAUSAL_KERNEL))" NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$(OUT)/cudnn_longfft_causal_conv1d_gpu"
	NVK_CUDNN_BN_FINALIZE_CUBIN="$(abspath $(DNN_BN_FINALIZE_KERNEL))" "$(OUT)/cudnn_legacy_fusedops_bn_finalize_gpu"
	NVK_CUDNN_CTC_CUBIN="$(abspath $(DNN_CTC_KERNEL))" "$(OUT)/cudnn_ctc_gpu_regression"
	NVK_CUDNN_CAUSAL_CONV1D_CUBIN="$(abspath $(DNN_CAUSAL_CONV_KERNEL))" "$(OUT)/cudnn_causal_conv1d_gpu_regression"
	NVK_CUDNN_CAUSAL_CONV1D_NWH_CUBIN="$(abspath $(DNN_CAUSAL_CONV_NWH_KERNEL))" "$(OUT)/cudnn_causal_conv1d_nwh_gpu_regression"
	NVK_CUDNN_BATCHNORM_TRAINING_CUBIN="$(abspath $(DNN_BATCHNORM_TRAINING_KERNEL))" "$(OUT)/cudnn_runtime_error"
	"$(OUT)/cudnn_seq_data"
	"$(OUT)/cudnn_error_callback"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_TRANSFORM_TENSOR_CUBIN="$(abspath $(DNN_TRANSFORM_TENSOR_KERNEL))" "$(OUT)/cudnn_transform_tensor"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_TRANSFORM_TENSOR_CUBIN="$(abspath $(DNN_TRANSFORM_TENSOR_KERNEL))" "$(OUT)/cudnn_transform_tensor_ex"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_TRANSFORM_TENSOR_CUBIN="$(abspath $(DNN_TRANSFORM_TENSOR_KERNEL))" "$(OUT)/cudnn_derive_filter_regression"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_BACKWARD_CUBIN="$(abspath $(DNN_BACKWARD_KERNEL))" NVK_CUDNN_BACKWARD_FFT_CUBIN="$(abspath $(DNN_BACKWARD_FFT_KERNEL))" NVK_CUDNN_TRANSFORM_TENSOR_CUBIN="$(abspath $(DNN_TRANSFORM_TENSOR_KERNEL))" "$(OUT)/cudnn_folded_conv_backward_data_probe"
	NVK_CUDNN_BACKWARD_FFT_CUBIN="$(abspath $(DNN_BACKWARD_FFT_KERNEL))" NVK_CUDNN_BACKWARD_CUBIN="$(abspath $(DNN_BACKWARD_KERNEL))" "$(OUT)/cudnn_conv2d_backward_fft_gpu"
	NVK_CUDNN_IM2COL_CUBIN="$(abspath $(DNN_IM2COL_KERNEL))" "$(OUT)/cudnn_im2col"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_BATCHNORM_CUBIN="$(abspath $(DNN_BATCHNORM_KERNEL))" NVK_CUDNN_BATCHNORM_TRAINING_CUBIN="$(abspath $(DNN_BATCHNORM_TRAINING_KERNEL))" "$(OUT)/cudnn_normalization"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_LRN_CUBIN="$(abspath $(DNN_LRN_KERNEL))" "$(OUT)/cudnn_lrn_reference"
	$(MAKE) test-cudnn-divnorm
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_REDUCE_CUBIN="$(abspath $(DNN_REDUCE_KERNEL))" "$(OUT)/cudnn_reduce"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_REDUCE_CUBIN="$(abspath $(DNN_REDUCE_KERNEL))" "$(OUT)/cudnn_reduce_half_float"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_DROPOUT_CUBIN="$(abspath $(DNN_DROPOUT_KERNEL))" "$(OUT)/cudnn_dropout"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_ACTIVATION_CUBIN="$(abspath $(DNN_ACTIVATION_KERNEL))" NVK_CUDNN_OP_TENSOR_CUBIN="$(abspath $(DNN_OP_TENSOR_KERNEL))" "$(OUT)/cudnn_convolution_bias_activation"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_BACKWARD_CUBIN="$(abspath $(DNN_BACKWARD_KERNEL))" NVK_CUDNN_CONV3D_CUBIN="$(abspath $(DNN_CONV3D_KERNEL))" NVK_CUDNN_POINTWISE_CUBIN="$(abspath $(DNN_POINTWISE_KERNEL))" NVK_CUDNN_BATCHNORM_GRAPH_CUBIN="$(abspath $(DNN_BATCHNORM_GRAPH_KERNEL))" NVK_CUDNN_BATCHNORM_TRAINING_CUBIN="$(abspath $(DNN_BATCHNORM_TRAINING_KERNEL))" NVK_CUDNN_RESAMPLE_CUBIN="$(abspath $(DNN_RESAMPLE_KERNEL))" NVK_CUDNN_RESAMPLE3D_CUBIN="$(abspath $(DNN_RESAMPLE3D_KERNEL))" NVK_CUDNN_CONV_BIAS_CUBIN="$(abspath $(DNN_BIAS_KERNEL))" "$(OUT)/cudnn_graph"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_NORM_FORWARD_CUBIN="$(abspath $(DNN_NORM_KERNEL))" NVK_CUDNN_POINTWISE_CUBIN="$(abspath $(DNN_POINTWISE_KERNEL))" "$(OUT)/cudnn_norm"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_NORM_BACKWARD_CUBIN="$(abspath $(DNN_NORM_BACKWARD_KERNEL))" "$(OUT)/cudnn_norm_backward"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_SDPA_FORWARD_CUBIN="$(abspath $(DNN_SDPA_KERNEL))" NVK_CUDNN_SDPA_BACKWARD_CUBIN="$(abspath $(DNN_SDPA_BACKWARD_KERNEL))" "$(OUT)/cudnn_sdpa"
	"$(CLANG_HOST_TEST)"
	"$(OUT)/runtime_launch_config" "$(KERNEL)"
	"$(OUT)/legacy_argument_sizes"
	"$(OUT)/ggml_scale_driver" tests/llama-scale/scale.sm_86.cubin
	"$(OUT)/stream_events"
	"$(OUT)/cuda_graph" "$(KERNEL)"
	"$(OUT)/async_memory"
	"$(OUT)/memory_pools"
	"$(OUT)/graph_memory"
	NVK_CUSPARSE_SPMV_CUBIN="$(abspath kernels/cusparse/spmv.sm_86.cubin)" "$(OUT)/cusparse_spmv"
	NVK_CUSPARSE_SPMM_CUBIN="$(abspath kernels/cusparse/spmm.sm_86.cubin)" "$(OUT)/cusparse_spmm"
	NVK_CUSPARSE_SPMV_COO_CUBIN="$(abspath $(SPMV_COO_KERNEL))" NVK_CUSPARSE_SPMM_COO_CUBIN="$(abspath $(SPMM_COO_KERNEL))" "$(OUT)/cusparse_coo"
	NVK_CUSPARSE_SPSV_CUBIN="$(abspath $(SPSV_KERNEL))" "$(OUT)/cusparse_spsv"
	NVK_CUSPARSE_LEGACY_CUBIN="$(abspath $(SPARSE_LEGACY_KERNEL))" "$(OUT)/cusparse_legacy_gpu"
	NVK_CUSPARSE_LEGACY_CUBIN="$(abspath $(SPARSE_LEGACY_KERNEL))" "$(OUT)/cusparse_csrgeam2_gpu"
	NVK_CUSPARSE_BSRMM_CUBIN="$(abspath kernels/cusparse/bsrmm_expand.sm_86.cubin)" "$(OUT)/cusparse_bsrmm_gpu"
	"$(OUT)/cusparse_bsrsv2_oracle_test"
	NVK_CUSPARSE_BSRSV2_CUBIN="$(abspath $(SPARSE_BSRSV2_KERNEL))" "$(OUT)/cusparse_bsrsv2_gpu"
	NVK_CUSPARSE_BSRSV2_COMPLEX_CUBIN="$(abspath $(SPARSE_BSRSV2_COMPLEX_KERNEL))" "$(OUT)/cusparse_bsrsv2_complex_gpu"
	python3 tests/cusparse_bsrsm2_oracle.py
	NVK_CUSPARSE_BSRSM2_CUBIN="$(abspath $(SPARSE_BSRSM2_KERNEL))" "$(OUT)/cusparse_bsrsm2_gpu"
	NVK_CUSPARSE_SDDMM_CUBIN="$(abspath $(SPARSE_SDDMM_KERNEL))" "$(OUT)/cusparse_sddmm_gpu"
	NVK_CUSPARSE_SPSV_CUBIN="$(abspath $(SPSV_KERNEL))" "$(OUT)/cusparse_spsm_gpu"
	NVK_CUSPARSE_SORT_CUBIN="$(abspath $(SPARSE_SORT_KERNEL))" "$(OUT)/cusparse_legacy_sort_gpu"
	NVK_CUSPARSE_SORT_CUBIN="$(abspath $(SPARSE_SORT_KERNEL))" "$(OUT)/cusparse_legacy_csr_sort_gpu"
	NVK_CUSPARSE_SPGEMM_CUBIN="$(abspath $(SPGEMM_KERNEL))" "$(OUT)/cusparse_spgemm"
	NVK_CUSOLVER_CUBIN="$(abspath $(SOLVER_KERNEL))" "$(OUT)/cusolver_cholesky"
	NVK_CUSOLVER_CUBIN="$(abspath $(SOLVER_KERNEL))" "$(OUT)/cusolver_cholesky_batched_gpu"
	NVK_CUSOLVER_COMPLEX_CUBIN="$(abspath $(SOLVER_COMPLEX_KERNEL))" "$(OUT)/cusolver_complex_cholesky_gpu"
	"$(OUT)/cusolver_eigen_oracle_test"
	NVK_CUSOLVER_EIGEN_CUBIN="$(abspath $(SOLVER_EIGEN_KERNEL))" "$(OUT)/cusolver_eigen_gpu"
	NVK_CUSOLVER_EIGEN_CUBIN="$(abspath $(SOLVER_EIGEN_KERNEL))" "$(OUT)/cusolver_syevj_gpu"
	NVK_CUSOLVER_GESVD_CUBIN="$(abspath $(SOLVER_GESVD_KERNEL))" "$(OUT)/cusolver_gesvd_gpu"
	NVK_CUSOLVER_COMPLEX_GESVD_CUBIN="$(abspath $(SOLVER_COMPLEX_GESVD_KERNEL))" "$(OUT)/cusolver_complex_gesvd_gpu"
	"$(OUT)/cusolver_gesvda_oracle_test"
	NVK_CUSOLVER_GESVDA_CUBIN="$(abspath $(SOLVER_GESVDA_KERNEL))" "$(OUT)/cusolver_gesvda_gpu"
	NVK_CUSOLVER_SYTRF_CUBIN="$(abspath $(SOLVER_SYTRF_KERNEL))" NVK_CUSOLVER_SYTRS_CUBIN="$(abspath $(SOLVER_SYTRS_KERNEL))" "$(OUT)/cusolver_sytrs_gpu"
	NVK_CUSOLVER_GESVDJ_CUBIN="$(abspath $(SOLVER_GESVDJ_KERNEL))" "$(OUT)/cusolver_gesvdj_gpu"
	NVK_CUSOLVER_CUBIN="$(abspath $(SOLVER_KERNEL))" NVK_CUSOLVER_POTRI_CUBIN="$(abspath $(SOLVER_POTRI_KERNEL))" "$(OUT)/cusolver_potri"
	NVK_CUSOLVER_LU_CUBIN="$(abspath $(SOLVER_LU_KERNEL))" "$(OUT)/cusolver_lu"
	NVK_CUSOLVER_LU_CUBIN="$(abspath $(SOLVER_LU_KERNEL))" "$(OUT)/cusolver_complex_lu_gpu"
	NVK_CUSOLVER_GEQRF_CUBIN="$(abspath $(SOLVER_QR_KERNEL))" "$(OUT)/cusolver_qr"
	NVK_CUSOLVER_GEQRF_CUBIN="$(abspath $(SOLVER_QR_KERNEL))" "$(OUT)/cusolver_xgeqrf_generic_gpu"
	NVK_CUSOLVER_COMPLEX_GEQRF_CUBIN="$(abspath $(SOLVER_COMPLEX_QR_KERNEL))" "$(OUT)/cusolver_complex_geqrf_gpu"
	NVK_CUSOLVER_COMPLEX_GEQRF_CUBIN="$(abspath $(SOLVER_COMPLEX_QR_KERNEL))" NVK_CUSOLVER_COMPLEX_UNGQR_CUBIN="$(abspath $(SOLVER_COMPLEX_UNGQR_KERNEL))" "$(OUT)/cusolver_complex_ungqr_gpu"
	NVK_CUSOLVER_COMPLEX_GEQRF_CUBIN="$(abspath $(SOLVER_COMPLEX_QR_KERNEL))" NVK_CUSOLVER_COMPLEX_UNMQR_CUBIN="$(abspath $(SOLVER_COMPLEX_UNMQR_KERNEL))" "$(OUT)/cusolver_complex_unmqr_gpu"
	NVK_CUSOLVER_GEQRF_CUBIN="$(abspath $(SOLVER_QR_KERNEL))" NVK_CUSOLVER_ORGQR_CUBIN="$(abspath $(SOLVER_ORGQR_KERNEL))" "$(OUT)/cusolver_orgqr"
	NVK_CUSOLVER_GEQRF_CUBIN="$(abspath $(SOLVER_QR_KERNEL))" NVK_CUSOLVER_ORMQR_CUBIN="$(abspath $(SOLVER_ORMQR_KERNEL))" "$(OUT)/cusolver_ormqr"
	"$(OUT)/nvrtc_extended_abi"
	"$(OUT)/nvrtc_flow_callback"
	"$(OUT)/nvrtc_type_name"
	NVK_CURAND_CUBIN="$(abspath $(CURAND_KERNEL))" "$(OUT)/curand_philox"
	NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$(OUT)/fft"
	NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$(OUT)/fft_double"
	NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$(OUT)/fft_plan_many"
	NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$(OUT)/fft_xt_workarea"
	"$(OUT)/cufft_library_metadata"
	"$(OUT)/cufft_plan_many64_abi"
	NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$(OUT)/cufft_plan_many64_gpu"
	"$(OUT)/cufft_plan3d_abi"
	"$(OUT)/cufft_estimate_cpu"
	NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$(OUT)/cufft_plan3d_c2c_gpu"
	NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$(OUT)/cufft_plan3d_z2z_gpu"
	NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$(OUT)/cufft_plan3d_real_gpu"
	NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$(OUT)/cufft_plan3d_real64_gpu"
	NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$(OUT)/cufft_plan3d_padded_gpu"
	NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$(OUT)/cufft_embedded_complex_gpu"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_BACKWARD_CUBIN="$(abspath $(DNN_BACKWARD_KERNEL))" NVK_CUDNN_ACTIVATION_CUBIN="$(abspath $(DNN_ACTIVATION_KERNEL))" "$(OUT)/library_streams"

test-cublas-batched: $(OUT)/cublas_gemm_batched_ex
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUBLAS_GEMM_BATCHED_EX_CUBIN="$(abspath $(BLAS_BATCHED_KERNEL))" "$(OUT)/cublas_gemm_batched_ex"

.PHONY: test-cudnn-batchnorm-inference-mixed
test-cudnn-batchnorm-inference-mixed: $(OUT)/cudnn_batchnorm_inference_mixed_gpu
	NVK_CUDNN_BATCHNORM_CUBIN="$(abspath $(DNN_BATCHNORM_KERNEL))" "$(OUT)/cudnn_batchnorm_inference_mixed_gpu"

test-cublas-strsm-batched: $(OUT)/cublas_strsm_batched
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUBLAS_STRSM_BATCHED_CUBIN="$(abspath $(BLAS_STRSM_BATCHED_KERNEL))" "$(OUT)/cublas_strsm_batched"

test-cublas-geqrf-batched: $(OUT)/cublas_geqrf_batched_gpu
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUBLAS_GEQRF_BATCHED_CUBIN="$(abspath $(BLAS_GEQRF_BATCHED_KERNEL))" "$(OUT)/cublas_geqrf_batched_gpu"

test-cublas-gels-batched: $(OUT)/cublas_gels_batched_gpu
	NVK_CUBLAS_GELS_BATCHED_CUBIN="$(abspath $(BLAS_GELS_BATCHED_KERNEL))" "$(OUT)/cublas_gels_batched_gpu"

test-cusolver-qr: $(OUT)/cusolver_qr
	NVK_CUSOLVER_GEQRF_CUBIN="$(abspath $(SOLVER_QR_KERNEL))" "$(OUT)/cusolver_qr"

test-cusolver-gesvd: $(OUT)/cusolver_gesvd_gpu
	NVK_CUSOLVER_GESVD_CUBIN="$(abspath $(SOLVER_GESVD_KERNEL))" "$(OUT)/cusolver_gesvd_gpu"

.PHONY: test-cudnn-rnn-dynamic
test-cudnn-rnn-dynamic: $(OUT)/cudnn_rnn_dynamic_f32_cuda
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" "$(OUT)/cudnn_rnn_dynamic_f32_cuda"

test-cusolver-lu: $(OUT)/cusolver_lu
	NVK_CUSOLVER_LU_CUBIN="$(abspath $(SOLVER_LU_KERNEL))" "$(OUT)/cusolver_lu"

test-device-reset: $(OUT)/device_reset
	"$(OUT)/device_reset" "$(KERNEL)"

# Use NVIDIA's Frontend, cuDNN and CUDA headers via CUDNN_FRONTEND_CPPFLAGS.
test-cudnn-frontend: $(DNN) $(RUNTIME) $(DNN_KERNEL) $(DNN_BACKWARD_KERNEL) $(DNN_CONV3D_KERNEL) $(DNN_POINTWISE_KERNEL) tests/cudnn_frontend.cpp tests/cudnn_test_float16.h $(DNN_BATCHNORM_GRAPH_KERNEL) $(DNN_BATCHNORM_TRAINING_KERNEL) $(DNN_RESAMPLE_KERNEL) $(DNN_RESAMPLE3D_KERNEL) $(DNN_REDUCE_KERNEL)
	$(CXX) $(CPPFLAGS) $(CFLAGS) $(WARNINGS) -std=c++17 $(CUDNN_FRONTEND_CPPFLAGS) tests/cudnn_frontend.cpp \
	    $(LOCAL_LINK) -lcudnn_nvk -lcudart_nvk $(LDFLAGS) -o "$(OUT)/cudnn_frontend"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_BACKWARD_CUBIN="$(abspath $(DNN_BACKWARD_KERNEL))" NVK_CUDNN_CONV3D_CUBIN="$(abspath $(DNN_CONV3D_KERNEL))" NVK_CUDNN_POINTWISE_CUBIN="$(abspath $(DNN_POINTWISE_KERNEL))" NVK_CUDNN_BATCHNORM_GRAPH_CUBIN="$(abspath $(DNN_BATCHNORM_GRAPH_KERNEL))" NVK_CUDNN_BATCHNORM_TRAINING_CUBIN="$(abspath $(DNN_BATCHNORM_TRAINING_KERNEL))" NVK_CUDNN_RESAMPLE_CUBIN="$(abspath $(DNN_RESAMPLE_KERNEL))" NVK_CUDNN_RESAMPLE3D_CUBIN="$(abspath $(DNN_RESAMPLE3D_KERNEL))" NVK_CUDNN_REDUCE_CUBIN="$(abspath $(DNN_REDUCE_KERNEL))" "$(OUT)/cudnn_frontend"

.PHONY: test-cudnn-dynamic-shape
test-cudnn-dynamic-shape: $(OUT)/cudnn_dynamic_shape $(BLAS_KERNEL) $(DNN_KERNEL) $(DNN_POINTWISE_KERNEL)
	@set -e; cache_file=$$(mktemp "$(OUT)/cudnn-cache.XXXXXXXX"); \
	    trap 'unlink "$$cache_file"' EXIT; \
	    export NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" \
	        NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" \
	        NVK_CUDNN_POINTWISE_CUBIN="$(abspath $(DNN_POINTWISE_KERNEL))"; \
	    "$(OUT)/cudnn_dynamic_shape"; \
	    "$(OUT)/cudnn_dynamic_shape" --save-cache "$$cache_file"; \
	    "$(OUT)/cudnn_dynamic_shape" --restore-cache "$$cache_file"

$(OUT)/cudnn_dynamic_shape: tests/cudnn_dynamic_shape.cpp $(DNN) $(RUNTIME)
	$(CXX) $(CPPFLAGS) $(CFLAGS) $(WARNINGS) -std=c++17 $(CUDNN_FRONTEND_CPPFLAGS) "$<" \
	    $(LOCAL_LINK) -lcudnn_nvk -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

# Requires the official NVIDIA cuDNN Frontend, cuDNN and CUDA headers via CUDNN_FRONTEND_CPPFLAGS.
test-cudnn-norm-frontend: $(DNN) $(RUNTIME) $(DNN_NORM_KERNEL) tests/cudnn_norm_frontend.cpp tests/cudnn_test_float16.h $(DNN_HEADERS)
	$(CXX) $(CPPFLAGS) $(CFLAGS) $(WARNINGS) -std=c++17 $(CUDNN_FRONTEND_CPPFLAGS) tests/cudnn_norm_frontend.cpp \
	    $(LOCAL_LINK) -lcudnn_nvk -lcudart_nvk $(LDFLAGS) -o "$(OUT)/cudnn_norm_frontend"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_NORM_FORWARD_CUBIN="$(abspath $(DNN_NORM_KERNEL))" "$(OUT)/cudnn_norm_frontend"

# Requires the official NVIDIA cuDNN Frontend, cuDNN and CUDA headers via CUDNN_FRONTEND_CPPFLAGS.
test-cudnn-norm-backward-frontend: $(DNN) $(RUNTIME) $(DNN_NORM_KERNEL) $(DNN_NORM_BACKWARD_KERNEL) tests/cudnn_norm_backward_frontend.cpp tests/cudnn_test_float16.h $(DNN_HEADERS)
	$(CXX) $(CPPFLAGS) $(CFLAGS) $(WARNINGS) -std=c++17 $(CUDNN_FRONTEND_CPPFLAGS) tests/cudnn_norm_backward_frontend.cpp \
	    $(LOCAL_LINK) -lcudnn_nvk -lcudart_nvk $(LDFLAGS) -o "$(OUT)/cudnn_norm_backward_frontend"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_NORM_FORWARD_CUBIN="$(abspath $(DNN_NORM_KERNEL))" NVK_CUDNN_NORM_BACKWARD_CUBIN="$(abspath $(DNN_NORM_BACKWARD_KERNEL))" "$(OUT)/cudnn_norm_backward_frontend"

test-cudnn-norm: $(OUT)/cudnn_norm
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_NORM_FORWARD_CUBIN="$(abspath $(DNN_NORM_KERNEL))" NVK_CUDNN_POINTWISE_CUBIN="$(abspath $(DNN_POINTWISE_KERNEL))" "$(OUT)/cudnn_norm"

test-cudnn-norm-backward: $(OUT)/cudnn_norm_backward
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_NORM_BACKWARD_CUBIN="$(abspath $(DNN_NORM_BACKWARD_KERNEL))" "$(OUT)/cudnn_norm_backward"

# Requires the caller to supply NVK_CUDA_NVJITLINK.
test-ptx: $(VECTOR) $(OUT)/ptxjit
	"$(VECTOR)" kernels/vector_add.clang.ptx
	"$(VECTOR)" --memory kernels/vector_add.clang.ptx


$(OUT)/calibrated_clock_cpu: tests/calibrated_clock_cpu.c calibrated_clock.c calibrated_clock.h | $(OUT)
	$(CC) $(CPPFLAGS) -I"$(VULKAN_HEADERS)" $(CFLAGS) -std=c11 $(WARNINGS) -I. \
	    tests/calibrated_clock_cpu.c calibrated_clock.c $(LDFLAGS) -lm -o "$@"

$(OUT)/kernel_trace_queue_cpu: tests/kernel_trace_queue_cpu.c kernel_trace_queue.c kernel_trace_queue.h kernel_trace_record.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -I. \
	    tests/kernel_trace_queue_cpu.c kernel_trace_queue.c $(LDFLAGS) -pthread -o "$@"

$(OUT)/trace_correlation_public_launch_cpu: tests/trace_correlation_public_launch_cpu.c runtime_launch.c trace_correlation.c trace_correlation.h cupti_activity_scope_bridge.c cupti_activity_bridge.h cupti_activity_scope_abi.h driver_state_lock.c | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude -I. \
	    -ffunction-sections -fdata-sections -pthread \
	    tests/trace_correlation_public_launch_cpu.c runtime_launch.c \
	    trace_correlation.c cupti_activity_scope_bridge.c driver_state_lock.c $(LDFLAGS) \
	    -Wl,-dead_strip -o "$@"

.PHONY: test-calibrated-clock-cpu test-kernel-trace-queue-cpu test-trace-correlation-public-launch-cpu
test-calibrated-clock-cpu: $(OUT)/calibrated_clock_cpu
	"$(OUT)/calibrated_clock_cpu"

test-kernel-trace-queue-cpu: $(OUT)/kernel_trace_queue_cpu
	"$(OUT)/kernel_trace_queue_cpu"

test-trace-correlation-public-launch-cpu: $(OUT)/trace_correlation_public_launch_cpu
	"$(OUT)/trace_correlation_public_launch_cpu"

$(OUT)/cuda_kernel_trace_gpu: tests/cuda_kernel_trace_gpu.c $(LIB) $(KERNEL)
	$(CC) $(CPPFLAGS) -I"$(VULKAN_HEADERS)" -I. -Iinclude $(CFLAGS) -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcuda_nvk $(LDFLAGS) -o "$@"

.PHONY: test-kernel-trace-gpu
test-kernel-trace-gpu: $(OUT)/cuda_kernel_trace_gpu $(KERNEL)
	"$(OUT)/cuda_kernel_trace_gpu" "$(KERNEL)"

$(OUT)/cupti_runtime_driver_join_gpu: tests/cupti_runtime_driver_join_gpu.c $(CUPTI_HEADERS) cupti_activity_bridge.h $(LIB) $(RUNTIME) $(CUPTI) $(KERNEL)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -I. -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcuda_nvk -lcudart_nvk -lcupti_nvk $(LDFLAGS) -o "$@"

.PHONY: test-cupti-activity-gpu
test-cupti-activity-gpu: $(OUT)/cupti_runtime_driver_join_gpu
	"$(OUT)/cupti_runtime_driver_join_gpu" "$(KERNEL)"
