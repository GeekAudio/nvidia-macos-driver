#include <cuda.h>
#include <ggml-backend.h>

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>

namespace {

using CuInit = CUresult (*)(unsigned int);
using GetMaxAllocationSize = CUresult (*)(size_t *, CUdevice);
using CudaBackendInit = ggml_backend_t (*)(int);

template <typename Function>
Function load_symbol(void *library, const char *name) {
    dlerror();
    auto function = reinterpret_cast<Function>(dlsym(library, name));
    const char *error = dlerror();
    if (error) {
        std::fprintf(stderr, "dlsym(%s): %s\n", name, error);
        return nullptr;
    }
    return function;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 3) {
        std::fprintf(stderr,
                     "usage: %s <libggml-cuda.dylib> <libcuda.dylib>\n",
                     argv[0]);
        return EXIT_FAILURE;
    }

    void *driver = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!driver) {
        std::fprintf(stderr, "dlopen driver failed: %s\n", dlerror());
        return EXIT_FAILURE;
    }
    const CuInit cu_init = load_symbol<CuInit>(driver, "cuInit");
    const GetMaxAllocationSize get_limit =
        load_symbol<GetMaxAllocationSize>(driver, "nvkCudaDeviceGetMaxAllocationSize");
    if (!cu_init || !get_limit || cu_init(0) != CUDA_SUCCESS) {
        std::fprintf(stderr, "could not initialize CUDA or resolve the private capacity query\n");
        dlclose(driver);
        return EXIT_FAILURE;
    }

    void *backend_library = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
    if (!backend_library) {
        std::fprintf(stderr, "dlopen backend failed: %s\n", dlerror());
        dlclose(driver);
        return EXIT_FAILURE;
    }
    const CudaBackendInit backend_init =
        load_symbol<CudaBackendInit>(backend_library, "ggml_backend_cuda_init");
    if (!backend_init) {
        dlclose(backend_library);
        dlclose(driver);
        return EXIT_FAILURE;
    }

    ggml_backend_t backend = backend_init(0);
    if (!backend) {
        std::fprintf(stderr, "ggml_backend_cuda_init(0) returned null\n");
        dlclose(backend_library);
        dlclose(driver);
        return EXIT_FAILURE;
    }

    size_t queried_limit = 0;
    const CUresult query_status = get_limit(&queried_limit, 0);
    ggml_backend_dev_t device = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buffer_type = device ? ggml_backend_dev_buffer_type(device) : nullptr;
    const size_t backend_limit = buffer_type ? ggml_backend_buft_get_max_size(buffer_type) : 0;
    bool ok = query_status == CUDA_SUCCESS && queried_limit != 0 &&
              backend_limit == queried_limit;
    if (!ok) {
        std::fprintf(stderr,
                     "max allocation limit mismatch: query_status=%d driver=%zu ggml=%zu\n",
                     static_cast<int>(query_status), queried_limit, backend_limit);
    } else {
        std::printf("PASS ggml CUDA allocation limit: %zu bytes (%.2f GiB) matches Vulkan query\n",
                    backend_limit,
                    static_cast<double>(backend_limit) / (1024.0 * 1024.0 * 1024.0));
    }

    ggml_backend_free(backend);
    dlclose(backend_library);
    dlclose(driver);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
