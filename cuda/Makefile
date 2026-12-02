CC = clang
CXX = clang++
CFLAGS ?= -O2 -g
VULKAN_HEADERS ?= $(HOME)/Vulkan-Headers/include
OUT ?= build
LIB = $(OUT)/libcuda_nvk.dylib
RUNTIME = $(OUT)/libcudart_nvk.dylib
BLAS = $(OUT)/libcublas_nvk.dylib
DNN = $(OUT)/libcudnn_nvk.dylib
FFT = $(OUT)/libcufft_nvk.dylib
VECTOR = $(OUT)/vector_add
GEMM = $(OUT)/matmul
CLANG_HOST_STUB = $(OUT)/clang_host_stub.o
CLANG_HOST_TEST = $(OUT)/clang_host_vector_add
KERNEL = kernels/vector_add.sm_86.cubin
CLANG_HOST_FATBIN = kernels/vector_add.sm_86.nvfatbin
BLAS_KERNEL = kernels/macuda/gemm.sm_86.cubin
DNN_KERNEL = kernels/cudnn/conv2d_f32.sm_86.cubin
DNN_BACKWARD_KERNEL = kernels/cudnn/conv2d_backward_f32.sm_86.cubin
DNN_POINTWISE_KERNEL = kernels/cudnn/pointwise_f32.sm_86.cubin
DNN_SOURCES = cudnn_api.c cudnn_error.c cudnn_backend.c cudnn_graph_plan.c cudnn_graph_execute.c cudnn_pointwise.c
DNN_HEADERS = include/cudnn.h include/cudnn_backend.h include/cudnn_graph.h include/cublas_v2.h cudnn_backend_internal.h cudnn_error_internal.h cudnn_graph_plan.h cudnn_matmul_internal.h cudnn_pointwise_internal.h
WARNINGS = -Wall -Wextra -Werror
LOCAL_LINK = -L"$(OUT)" -Wl,-rpath,@loader_path
DRIVER_SOURCES = backend.c cuda_subset.c device_info.c module_image.c fatbin_image.c ptx_loader.c
RUNTIME_SOURCES = runtime_api.c runtime_entrypoints.c runtime_launch.c fatbin_image.c
ELF_HOST = ../dlss/elfhost.c ../dlss/lnxlibc.c
ELF_HEADERS = ../dlss/elfhost.h ../dlss/lnxlibc.h
ALIASES = $(OUT)/libcuda.dylib $(OUT)/libcudart.dylib $(OUT)/libcublas.dylib $(OUT)/libcudnn.dylib $(OUT)/libcufft.dylib

.PHONY: all test test-ptx test-cudnn-frontend probe
all: $(ALIASES) $(VECTOR) $(GEMM) $(OUT)/function_resources $(OUT)/runtime_matmul $(OUT)/gemm_ex $(OUT)/cudnn_forward $(OUT)/cudnn_backward $(OUT)/cudnn_graph $(OUT)/runtime_vector_add $(CLANG_HOST_TEST) $(OUT)/stream_events $(OUT)/library_streams $(OUT)/async_memory $(OUT)/fft $(OUT)/ptxjit $(OUT)/make_nvfatbin

$(OUT):
	mkdir -p "$@"

$(LIB): Makefile $(DRIVER_SOURCES) backend.h cuda_subset.h ptx_loader.h fatbin_image.h runtime_internal.h include/cuda_runtime_api.h | $(OUT)
	$(CC) $(CPPFLAGS) -I"$(VULKAN_HEADERS)" $(CFLAGS) -std=c11 $(WARNINGS) \
	    -dynamiclib -Wl,-install_name,@rpath/libcuda_nvk.dylib \
	    '-Wl,-exported_symbol,_cu[A-Z]*' '-Wl,-exported_symbol,_nvkCuModuleLoadCubin' \
	    '-Wl,-exported_symbol,_nvkCuFunctionGetParameter*' \
	    '-Wl,-exported_symbol,_nvkCuDeviceGetRuntimeProperties' \
	    $(DRIVER_SOURCES) $(LDFLAGS) -o "$@"

$(RUNTIME): Makefile $(RUNTIME_SOURCES) runtime_internal.h fatbin_image.h include/cuda_runtime_api.h include/cuda_runtime.h cuda_subset.h $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcudart_nvk.dylib \
	    '-Wl,-exported_symbol,_cuda[A-Z]*' '-Wl,-exported_symbol,___cuda*' \
	    $(RUNTIME_SOURCES) $(LOCAL_LINK) -lcuda_nvk $(LDFLAGS) -o "$@"

$(BLAS): Makefile cublas_api.c include/cublas_v2.h include/cuda_runtime_api.h cuda_subset.h $(RUNTIME) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcublas_nvk.dylib '-Wl,-exported_symbol,_cublas*' \
	    cublas_api.c $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(DNN): Makefile $(DNN_SOURCES) $(DNN_HEADERS) include/cuda_runtime_api.h kernels/cudnn/conv2d_f32_abi.h cuda_subset.h $(BLAS) $(RUNTIME) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcudnn_nvk.dylib '-Wl,-exported_symbol,_cudnn*' \
	    $(DNN_SOURCES) $(LOCAL_LINK) -lcublas_nvk -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(FFT): Makefile cufft_api.c kernels/cufft/fft32_abi.h include/cufft.h include/cuda_runtime_api.h cuda_subset.h $(RUNTIME) $(LIB)
	$(CC) $(CPPFLAGS) $(CFLAGS) -Iinclude -std=c11 $(WARNINGS) -dynamiclib \
	    -Wl,-install_name,@rpath/libcufft_nvk.dylib '-Wl,-exported_symbol,_cufft*' \
	    cufft_api.c $(LOCAL_LINK) -lcudart_nvk -lcuda_nvk $(LDFLAGS) -o "$@"

$(OUT)/libcufft.dylib: $(FFT)
	ln -sfn libcufft_nvk.dylib "$@"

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

$(OUT)/runtime_matmul $(OUT)/gemm_ex: $(OUT)/%: tests/%.c include/cublas_v2.h include/cuda_runtime_api.h $(OUT)/libcublas.dylib $(OUT)/libcudart.dylib
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 $(WARNINGS) -Iinclude "$<" \
	    $(LOCAL_LINK) -lcudart -lcublas $(LDFLAGS) -o "$@"

$(OUT)/cudnn_forward $(OUT)/cudnn_backward $(OUT)/cudnn_graph: $(OUT)/%: tests/%.c $(DNN_HEADERS) include/cuda_runtime_api.h $(OUT)/libcudnn.dylib $(OUT)/libcudart.dylib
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

$(OUT)/ptxjit: kernels/ptxjit.c $(ELF_HOST) $(ELF_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I../dlss kernels/ptxjit.c $(ELF_HOST) -liconv $(LDFLAGS) -o "$@"

$(OUT)/make_nvfatbin: tests/make_nvfatbin.c $(ELF_HOST) $(ELF_HEADERS) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -I../dlss -std=gnu11 $(WARNINGS) \
	    tests/make_nvfatbin.c $(ELF_HOST) -liconv -pthread $(LDFLAGS) -o "$@"

probe: $(VECTOR)
	"$(VECTOR)" --probe

test: all
	"$(VECTOR)" "$(KERNEL)"
	"$(OUT)/function_resources" "$(KERNEL)"
	"$(VECTOR)" --memory "$(KERNEL)"
	"$(VECTOR)" --memory kernels/vector_add.sm_86.nvfatbin
	"$(GEMM)" "$(BLAS_KERNEL)"
	"$(OUT)/runtime_vector_add" "$(KERNEL)"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" "$(OUT)/runtime_matmul"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" "$(OUT)/gemm_ex"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" "$(OUT)/cudnn_forward"
	NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_BACKWARD_CUBIN="$(abspath $(DNN_BACKWARD_KERNEL))" "$(OUT)/cudnn_backward"
	NVK_CUDA_GEMM_CUBIN="$(abspath $(BLAS_KERNEL))" NVK_CUDNN_CUBIN="$(abspath $(DNN_KERNEL))" NVK_CUDNN_BACKWARD_CUBIN="$(abspath $(DNN_BACKWARD_KERNEL))" NVK_CUDNN_POINTWISE_CUBIN="$(abspath $(DNN_POINTWISE_KERNEL))" "$(OUT)/cudnn_graph"
	"$(CLANG_HOST_TEST)"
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
