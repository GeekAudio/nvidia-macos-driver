CC = clang
CXX = clang++
CFLAGS ?= -O2 -g
VULKAN_HEADERS ?= $(HOME)/Vulkan-Headers/include
OUT ?= build
LIB = $(OUT)/libcuda_nvk.dylib
RUNTIME = $(OUT)/libcudart_nvk.dylib
BLAS = $(OUT)/libcublas_nvk.dylib
BLASLT = $(OUT)/libcublasLt_nvk.dylib
DNN = $(OUT)/libcudnn_nvk.dylib
FFT = $(OUT)/libcufft_nvk.dylib
NVVM = $(OUT)/libnvvm_nvk.dylib
NVVM_HEADERS = nvvm_compile_internal.h nvvm_wire.h include/nvvm.h
VECTOR = $(OUT)/vector_add
GEMM = $(OUT)/matmul
CLANG_HOST_STUB = $(OUT)/clang_host_stub.o
CLANG_HOST_TEST = $(OUT)/clang_host_vector_add
KERNEL = kernels/vector_add.sm_86.cubin
CLANG_HOST_FATBIN = kernels/vector_add.sm_86.nvfatbin
BLAS_KERNEL = kernels/macuda/gemm.sm_86.cubin
BLASLT_KERNEL = kernels/cublaslt/gemm.sm_86.cubin
DNN_KERNEL = kernels/cudnn/conv2d_f32.sm_86.cubin
DNN_BACKWARD_KERNEL = kernels/cudnn/conv2d_backward_f32.sm_86.cubin
DNN_POINTWISE_KERNEL = kernels/cudnn/pointwise_f32.sm_86.cubin
DNN_SOFTMAX_KERNEL = kernels/cudnn/softmax_f32.sm_86.cubin
DNN_SOURCES = cudnn_api.c cudnn_error.c cudnn_backend.c cudnn_graph_plan.c cudnn_graph_execute.c cudnn_pointwise.c
DNN_HEADERS = include/cudnn.h include/cudnn_backend.h include/cudnn_graph.h include/cublas_v2.h cudnn_backend_internal.h cudnn_error_internal.h cudnn_graph_plan.h cudnn_matmul_internal.h cudnn_pointwise_internal.h
WARNINGS = -Wall -Wextra -Werror
LOCAL_LINK = -L"$(OUT)" -Wl,-rpath,@loader_path
DRIVER_SOURCES = backend.c cuda_subset.c device_info.c module_image.c fatbin_image.c ptx_loader.c driver_link.c
RUNTIME_SOURCES = runtime_api.c runtime_entrypoints.c runtime_launch.c fatbin_image.c
ELF_HOST = ../dlss/elfhost.c ../dlss/lnxlibc.c
ELF_HEADERS = ../dlss/elfhost.h ../dlss/lnxlibc.h
ALIASES = $(OUT)/libcuda.dylib $(OUT)/libcudart.dylib $(OUT)/libcublas.dylib $(OUT)/libcublasLt.dylib $(OUT)/libcudnn.dylib $(OUT)/libcufft.dylib $(OUT)/libnvvm.dylib

.PHONY: all test test-ptx test-cudnn-frontend test-link test-external-call test-nvvm test-nvvm-gpu test-numba-jit test-numba-libdevice probe
all: $(OUT)/driver_link $(OUT)/nvvm_abi $(OUT)/nvvm_compile $(OUT)/nvvm_vector
all: $(ALIASES) $(VECTOR) $(GEMM) $(OUT)/function_resources $(OUT)/runtime_matmul $(OUT)/gemm_ex $(OUT)/cublaslt_matmul $(OUT)/ggml_scale_driver $(OUT)/cudnn_forward $(OUT)/cudnn_backward $(OUT)/cudnn_softmax $(OUT)/cudnn_graph $(OUT)/runtime_vector_add $(CLANG_HOST_TEST) $(OUT)/runtime_launch_config $(OUT)/stream_events $(OUT)/library_streams $(OUT)/async_memory $(OUT)/fft $(OUT)/ptxjit $(OUT)/make_nvfatbin

$(OUT):
	mkdir -p "$@"

$(LIB): Makefile $(DRIVER_SOURCES) backend.h cuda_subset.h driver_link_internal.h cubin_elf.h ptx_loader.h fatbin_image.h runtime_internal.h include/cuda_runtime_api.h | $(OUT)
	$(CC) $(CPPFLAGS) -I"$(VULKAN_HEADERS)" $(CFLAGS) -std=c11 $(WARNINGS) \
	    -dynamiclib -Wl,-install_name,@rpath/libcuda_nvk.dylib \
	    '-Wl,-exported_symbol,_cu[A-Z]*' '-Wl,-exported_symbol,_nvkCuModuleLoadCubin' \
	    '-Wl,-exported_symbol,_nvkCuFunctionGetParameter*' \
	    '-Wl,-exported_symbol,_nvkCuDeviceGetRuntimeProperties' \
	    $(DRIVER_SOURCES) $(LDFLAGS) -o "$@"

$(RUNTIME): Makefile $(RUNTIME_SOURCES) runtime_internal.h cubin_elf.h fatbin_image.h include/cuda_runtime_api.h include/cuda_runtime.h cuda_subset.h $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcudart_nvk.dylib \
	    '-Wl,-exported_symbol,_cuda[A-Z]*' '-Wl,-exported_symbol,___cuda*' \
	    $(RUNTIME_SOURCES) $(LOCAL_LINK) -lcuda_nvk $(LDFLAGS) -o "$@"

$(BLAS): Makefile cublas_api.c include/cublas_v2.h include/cuda_runtime_api.h cuda_subset.h $(RUNTIME) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcublas_nvk.dylib '-Wl,-exported_symbol,_cublas*' \
	    cublas_api.c $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(BLASLT): Makefile cublaslt_desc.c cublaslt_matmul.c cublaslt_internal.h cublaslt_overlap.h kernels/cublaslt/gemm_abi.h include/cublasLt.h include/cublas_v2.h include/cuda_runtime_api.h cuda_subset.h $(RUNTIME) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcublasLt_nvk.dylib '-Wl,-exported_symbol,_cublasLt*' \
	    cublaslt_desc.c cublaslt_matmul.c $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(OUT)/libcublasLt.dylib: $(BLASLT)
	ln -sfn libcublasLt_nvk.dylib "$@"

$(DNN): Makefile $(DNN_SOURCES) $(DNN_HEADERS) include/cuda_runtime_api.h kernels/cudnn/conv2d_f32_abi.h kernels/cudnn/softmax_f32_abi.h cuda_subset.h $(BLAS) $(RUNTIME) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcudnn_nvk.dylib '-Wl,-exported_symbol,_cudnn*' \
	    $(DNN_SOURCES) $(LOCAL_LINK) -lcublas_nvk -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(FFT): Makefile cufft_api.c kernels/cufft/fft32_abi.h include/cufft.h include/cuda_runtime_api.h cuda_subset.h $(RUNTIME) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcufft_nvk.dylib '-Wl,-exported_symbol,_cufft*' \
	    cufft_api.c $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(OUT)/libcufft.dylib: $(FFT)
	ln -sfn libcufft_nvk.dylib "$@"

$(NVVM): Makefile nvvm_api.c nvvm_transport.c $(NVVM_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libnvvm_nvk.dylib '-Wl,-exported_symbol,_nvvm*' \
	    nvvm_api.c nvvm_transport.c $(LDFLAGS) -o "$@"

$(OUT)/libnvvm.dylib: $(NVVM)
	ln -sfn libnvvm_nvk.dylib "$@"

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

$(OUT)/cubin_elf_test: tests/cubin_elf.c cubin_elf.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) "$<" -o "$@"

$(OUT)/runtime_launch_config: tests/runtime_launch_config.c include/cuda_runtime.h include/cuda_runtime_api.h $(OUT)/libcuda.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcudart -lcuda $(LDFLAGS) -o "$@"

$(OUT)/cublaslt_overlap: tests/cublaslt_overlap.c cublaslt_overlap.h | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) "$<" -o "$@"

$(OUT)/ggml_scale_driver: tests/llama-scale/scale_driver.c include/cuda.h cuda_subset.h $(OUT)/libcuda.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcuda $(LDFLAGS) -o "$@"

$(OUT)/cublaslt_matmul: tests/cublaslt_matmul.c include/cublasLt.h include/cublas_v2.h include/cuda_runtime_api.h include/cuda.h cuda_subset.h $(OUT)/libcublasLt.dylib $(OUT)/libcudart.dylib $(OUT)/libcuda.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) "$<" \
	    $(LOCAL_LINK) -lcublasLt -lcudart -lcuda $(LDFLAGS) -o "$@"

$(OUT)/runtime_matmul $(OUT)/gemm_ex: $(OUT)/%: tests/%.c include/cublas_v2.h include/cuda_runtime_api.h $(OUT)/libcublas.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcublas $(LDFLAGS) -o "$@"

$(OUT)/cudnn_forward $(OUT)/cudnn_backward $(OUT)/cudnn_softmax $(OUT)/cudnn_graph: $(OUT)/%: tests/%.c $(DNN_HEADERS) include/cuda_runtime_api.h $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/runtime_vector_add: runtime_vector_add.cpp $(OUT)/libcudart.dylib
	$(CXX) $(CPPFLAGS) $(CFLAGS) -std=c++17 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart $(LDFLAGS) -o "$@"

$(CLANG_HOST_STUB) $(OUT)/stream_events.o $(OUT)/async_memory.o: $(OUT)/%.o: tests/%.cu tests/clang_host_compat.h $(CLANG_HOST_FATBIN) include/cuda.h include/cuda_runtime.h include/cuda_runtime_api.h cuda_subset.h | $(OUT)
	$(CXX) $(CPPFLAGS) $(CFLAGS) $(WARNINGS) -x cuda --cuda-host-only --cuda-gpu-arch=sm_86 \
	    -nocudainc -nocudalib -Iinclude -I. -include tests/clang_host_compat.h \
	    -Xclang -fcuda-include-gpubinary -Xclang "$(CLANG_HOST_FATBIN)" \
	    -c "$<" -o "$@"

$(CLANG_HOST_TEST): $(CLANG_HOST_STUB) $(RUNTIME) $(LIB)
	$(CXX) "$<" $(LOCAL_LINK) -lcudart_nvk $(LDFLAGS) -o "$@"

$(OUT)/stream_events $(OUT)/async_memory: $(OUT)/%: $(OUT)/%.o $(RUNTIME) $(LIB)
	$(CXX) "$<" $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(OUT)/library_streams: tests/library_streams.c include/cublas_v2.h include/cudnn.h include/cuda_runtime_api.h $(OUT)/libcudart.dylib $(OUT)/libcublas.dylib $(OUT)/libcudnn.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcublas -lcudnn $(LDFLAGS) -o "$@"

$(OUT)/ptxjit: kernels/ptxjit.c cubin_elf.h $(ELF_HOST) $(ELF_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I../dlss kernels/ptxjit.c $(ELF_HOST) -liconv $(LDFLAGS) -o "$@"

$(OUT)/make_nvfatbin: tests/make_nvfatbin.c $(ELF_HOST) $(ELF_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I../dlss -std=gnu11 $(WARNINGS) \
	    tests/make_nvfatbin.c $(ELF_HOST) -liconv -pthread $(LDFLAGS) -o "$@"

probe: $(VECTOR)
	"$(VECTOR)" --probe

test: all $(OUT)/cubin_elf_test $(OUT)/cublaslt_overlap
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
	NVK_CUBLASLT_GEMM_CUBIN="$(abspath $(BLASLT_KERNEL))" "$(OUT)/cublaslt_matmul"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" "$(OUT)/cudnn_forward"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_SOFTMAX_CUBIN="$(abspath $(DNN_SOFTMAX_KERNEL))" "$(OUT)/cudnn_softmax"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_BACKWARD_CUBIN="$(abspath $(DNN_BACKWARD_KERNEL))" "$(OUT)/cudnn_backward"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_BACKWARD_CUBIN="$(abspath $(DNN_BACKWARD_KERNEL))" NVK_CUDNN_POINTWISE_CUBIN="$(abspath $(DNN_POINTWISE_KERNEL))" "$(OUT)/cudnn_graph"
	"$(CLANG_HOST_TEST)"
	"$(OUT)/runtime_launch_config" "$(KERNEL)"
	"$(OUT)/ggml_scale_driver" tests/llama-scale/scale.sm_86.cubin
	"$(OUT)/stream_events"
	"$(OUT)/async_memory"
	NVK_CUFFT_CUBIN="$(abspath kernels/cufft/fft_kernels.sm_86.cubin)" "$(OUT)/fft"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_BACKWARD_CUBIN="$(abspath $(DNN_BACKWARD_KERNEL))" "$(OUT)/library_streams"

# Use NVIDIA's Frontend, cuDNN and CUDA headers via CUDNN_FRONTEND_CPPFLAGS.
test-cudnn-frontend: $(DNN) $(RUNTIME) tests/cudnn_frontend.cpp
	$(CXX) $(CPPFLAGS) $(CFLAGS) $(WARNINGS) -std=c++17 $(CUDNN_FRONTEND_CPPFLAGS) tests/cudnn_frontend.cpp \
	    $(LOCAL_LINK) -lcudnn_nvk -lcudart_nvk $(LDFLAGS) -o "$(OUT)/cudnn_frontend"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_POINTWISE_CUBIN="$(abspath $(DNN_POINTWISE_KERNEL))" "$(OUT)/cudnn_frontend"

# Requires the caller to supply NVK_CUDA_NVJITLINK.
test-ptx: $(VECTOR) $(OUT)/ptxjit
	"$(VECTOR)" kernels/vector_add.clang.ptx
	"$(VECTOR)" --memory kernels/vector_add.clang.ptx
