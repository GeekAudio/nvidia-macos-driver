#include <nvrtc.h>

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    bool compile_optixir = argc == 2 && strcmp(argv[1], "--compile-optix") == 0;
    if (argc > 2 || (argc == 2 && !compile_optixir)) {
        fputs("usage: nvrtc_extended_abi [--compile-optix]\n", stderr);
        return 2;
    }

    nvrtcResult (*get_optixir_size)(nvrtcProgram, size_t *) =
        nvrtcGetOptiXIRSize;
    nvrtcResult (*get_optixir)(nvrtcProgram, char *) = nvrtcGetOptiXIR;
    nvrtcResult (*get_pch_status)(nvrtcProgram) = nvrtcGetPCHCreateStatus;
    nvrtcResult (*get_pch_required_size)(nvrtcProgram, size_t *) =
        nvrtcGetPCHHeapSizeRequired;
    nvrtcResult (*get_pch_heap_size)(size_t *) = nvrtcGetPCHHeapSize;
    nvrtcResult (*set_pch_heap_size)(size_t) = nvrtcSetPCHHeapSize;
    size_t size = 0;
    size_t default_heap_size = 0;
    if (get_pch_heap_size(NULL) != NVRTC_ERROR_INVALID_INPUT) {
        fputs("NVRTC global PCH getter accepted a null output\n", stderr);
        return 1;
    }
    const size_t requested_heap_size = 8u * 1024u * 1024u;
    size_t configured_heap_size = 0;
    if (compile_optixir) {
        if (get_pch_heap_size(&default_heap_size) != NVRTC_SUCCESS) {
            fputs("NVRTC global PCH getter could not read the worker default\n",
                  stderr);
            return 1;
        }
        if (set_pch_heap_size(0) != NVRTC_SUCCESS) {
            fputs("NVRTC global PCH heap could not be disabled\n", stderr);
            return 1;
        }
        size = SIZE_MAX;
        if (get_pch_heap_size(&size) != NVRTC_SUCCESS || size != 0) {
            fputs("NVRTC global PCH heap disable policy did not persist\n",
                  stderr);
            return 1;
        }
        if (set_pch_heap_size(requested_heap_size) != NVRTC_SUCCESS) {
            fputs("NVRTC global PCH heap could not be resized\n", stderr);
            return 1;
        }
        size = 0;
        if (get_pch_heap_size(&size) != NVRTC_SUCCESS ||
            size < requested_heap_size) {
            fprintf(stderr,
                    "NVRTC global PCH heap did not retain its requested "
                    "minimum (requested=%zu, actual=%zu)\n",
                    requested_heap_size, size);
            return 1;
        }
        configured_heap_size = size;
    }
    if (get_optixir_size(NULL, &size) != NVRTC_ERROR_INVALID_PROGRAM ||
        get_optixir(NULL, (char *)&size) != NVRTC_ERROR_INVALID_PROGRAM ||
        get_pch_status(NULL) != NVRTC_ERROR_INVALID_PROGRAM ||
        get_pch_required_size(NULL, &size) != NVRTC_ERROR_INVALID_PROGRAM) {
        fputs("NVRTC extended APIs did not preserve invalid-handle ABI behavior\n",
              stderr);
        return 1;
    }

    nvrtcProgram program = NULL;
    const char source[] =
        "extern \"C\" __global__ void nvrtc_optix_probe(unsigned int *out) {\n"
        "  out[0] = 1u;\n"
        "}\n";
    if (nvrtcCreateProgram(&program, source, "nvrtc_extended_abi.cu",
                           0, NULL, NULL) != NVRTC_SUCCESS) {
        fputs("NVRTC could not create the CPU-only ABI probe program\n", stderr);
        return 1;
    }
    if (get_pch_status(program) != NVRTC_ERROR_NO_PCH_CREATE_ATTEMPTED ||
        get_pch_required_size(program, &size) != NVRTC_ERROR_INVALID_INPUT) {
        fputs("NVRTC PCH queries returned an unexpected precompile state\n",
              stderr);
        (void)nvrtcDestroyProgram(&program);
        return 1;
    }
    if (compile_optixir) {
        const char *options[] = {
            "--gpu-architecture=compute_86", "--optix-ir", "--std=c++14"
        };
        nvrtcResult result = nvrtcCompileProgram(
            program, (int)(sizeof(options) / sizeof(options[0])), options);
        if (result != NVRTC_SUCCESS) {
            fprintf(stderr, "NVRTC compile-only OptiX probe failed: %s\n",
                    nvrtcGetErrorString(result));
            (void)nvrtcDestroyProgram(&program);
            return 1;
        }
        nvrtcResult pch_status = get_pch_status(program);
        size_t required_pch_size = 0;
        nvrtcResult pch_size_status =
            get_pch_required_size(program, &required_pch_size);
        nvrtcResult optixir_size_status = get_optixir_size(program, &size);
        if (pch_status != NVRTC_ERROR_NO_PCH_CREATE_ATTEMPTED ||
            pch_size_status < NVRTC_SUCCESS ||
            pch_size_status > NVRTC_ERROR_CANCELLED ||
            optixir_size_status != NVRTC_SUCCESS || size == 0) {
            fprintf(stderr,
                    "NVRTC compile-only OptiX output query failed "
                    "(PCH=%d, PCH size status=%d, required=%zu, "
                    "OptiX size status=%d, bytes=%zu)\n",
                    pch_status, pch_size_status, required_pch_size,
                    optixir_size_status, size);
            (void)nvrtcDestroyProgram(&program);
            return 1;
        }
        char *optixir = malloc(size);
        if (!optixir || get_optixir(program, optixir) != NVRTC_SUCCESS) {
            fputs("NVRTC could not return its OptiX IR bytes\n", stderr);
            free(optixir);
            (void)nvrtcDestroyProgram(&program);
            return 1;
        }
        free(optixir);
    }
    if (nvrtcDestroyProgram(&program) != NVRTC_SUCCESS) {
        fputs("NVRTC could not destroy the CPU-only ABI probe program\n", stderr);
        return 1;
    }

    if (compile_optixir &&
        set_pch_heap_size(default_heap_size) != NVRTC_SUCCESS) {
        fputs("NVRTC global PCH heap could not restore its original size\n",
              stderr);
        return 1;
    }

    if (compile_optixir)
        printf("NVRTC PCH heap worker default=%zu configured=%zu\n",
               default_heap_size, configured_heap_size);
    puts(compile_optixir
             ? "PASS NVRTC OptiX IR and process-wide PCH heap APIs (no GPU launch)"
             : "PASS NVRTC OptiX IR and PCH null-input ABI (no vendor worker)");
    return 0;
}
