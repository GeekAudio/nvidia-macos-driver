#include <nvrtc.h>

#include <stdbool.h>
#include <stdio.h>
#include <string.h>

struct callback_state {
    unsigned int calls;
    bool cancel;
    bool invalid_arguments;
};

static int flow_callback(void *payload, void *reserved)
{
    struct callback_state *state = payload;
    if (!state)
        return 1;
    state->calls++;
    if (reserved != NULL)
        state->invalid_arguments = true;
    return state->cancel ? 1 : 0;
}

static nvrtcResult compile_with_callback(struct callback_state *state,
                                         nvrtcProgram *program_out)
{
    static const char source[] =
        "extern \"C\" __global__ void nvrtc_flow_probe(unsigned int *out) {\n"
        "  out[0] = 42u;\n"
        "}\n";
    static const char *const options[] = {
        "--gpu-architecture=compute_86", "--std=c++14"
    };
    nvrtcProgram program = NULL;
    nvrtcResult result = nvrtcCreateProgram(
        &program, source, "nvrtc_flow_callback.cu", 0, NULL, NULL);
    if (result != NVRTC_SUCCESS)
        return result;
    result = nvrtcSetFlowCallback(program, flow_callback, state);
    if (result == NVRTC_SUCCESS)
        result = nvrtcCompileProgram(
            program, (int)(sizeof(options) / sizeof(options[0])), options);
    if (program_out)
        *program_out = program;
    else
        (void)nvrtcDestroyProgram(&program);
    return result;
}

int main(void)
{
    struct callback_state successful = {0};
    if (nvrtcSetFlowCallback(NULL, flow_callback, &successful) !=
        NVRTC_ERROR_INVALID_PROGRAM) {
        fputs("flow callback accepted an invalid program handle\n", stderr);
        return 1;
    }
    nvrtcProgram program = NULL;
    nvrtcResult result = compile_with_callback(&successful, &program);
    if (result != NVRTC_SUCCESS || successful.calls == 0 ||
        successful.invalid_arguments) {
        fprintf(stderr,
                "continuing callback compile failed (result=%s, calls=%u, "
                "bad-arguments=%d)\n",
                nvrtcGetErrorString(result), successful.calls,
                successful.invalid_arguments);
        if (program)
            (void)nvrtcDestroyProgram(&program);
        return 1;
    }
    size_t ptx_size = 0;
    if (nvrtcGetPTXSize(program, &ptx_size) != NVRTC_SUCCESS || ptx_size == 0) {
        fputs("continuing callback compile produced no PTX\n", stderr);
        (void)nvrtcDestroyProgram(&program);
        return 1;
    }
    (void)nvrtcDestroyProgram(&program);

    struct callback_state cancelled = {.cancel = true};
    result = compile_with_callback(&cancelled, NULL);
    if (result != NVRTC_ERROR_CANCELLED || cancelled.calls == 0 ||
        cancelled.invalid_arguments) {
        fprintf(stderr,
                "cancel callback compile returned %s (calls=%u, "
                "bad-arguments=%d), expected NVRTC_ERROR_CANCELLED\n",
                nvrtcGetErrorString(result), cancelled.calls,
                cancelled.invalid_arguments);
        return 1;
    }
    printf("PASS NVRTC flow callback continue (%u callback(s)) and in-flight "
           "cancel (%u callback(s)); no GPU launch\n",
           successful.calls, cancelled.calls);
    return 0;
}
