CC = clang
CFLAGS ?= -O2 -g
VULKAN_HEADERS ?= $(HOME)/Vulkan-Headers/include
OUT ?= build
LIB = $(OUT)/libcuda_nvk.dylib
VECTOR = $(OUT)/vector_add
GEMM = $(OUT)/matmul
KERNEL = kernels/vector_add.sm_86.cubin

.PHONY: all test probe
all: $(LIB) $(VECTOR) $(GEMM)

$(OUT):
	mkdir -p "$@"

$(LIB): backend.c backend.h cuda_subset.c cuda_subset.h | $(OUT)
	$(CC) $(CPPFLAGS) -I"$(VULKAN_HEADERS)" $(CFLAGS) -std=c11 -Wall -Wextra -Werror \
	    -dynamiclib -Wl,-install_name,@rpath/libcuda_nvk.dylib \
	    '-Wl,-exported_symbol,_cu[A-Z]*' backend.c cuda_subset.c $(LDFLAGS) -o "$@"

$(VECTOR) $(GEMM): $(OUT)/%: %.c cuda_subset.h $(LIB) | $(OUT)
	$(CC) $(CPPFLAGS) $(CFLAGS) -std=c11 -Wall -Wextra -Werror "$<" \
	    -L"$(OUT)" -lcuda_nvk -Wl,-rpath,@loader_path $(LDFLAGS) -o "$@"

probe: all
	"$(VECTOR)" --probe

test: all
	"$(VECTOR)" "$(KERNEL)"
	"$(GEMM)" kernels/macuda/gemm.sm_86.cubin
