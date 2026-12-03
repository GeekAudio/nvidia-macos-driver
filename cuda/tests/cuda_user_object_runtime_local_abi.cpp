#include <cuda_runtime_api.h>

#include <type_traits>

using RuntimeCreate = cudaError_t (CUDARTAPI *)(
    cudaUserObject_t *, void *, cudaHostFn_t, unsigned int, unsigned int);
using RuntimeObjectRef = cudaError_t (CUDARTAPI *)(cudaUserObject_t, unsigned int);
using RuntimeGraphRetain = cudaError_t (CUDARTAPI *)(
    cudaGraph_t, cudaUserObject_t, unsigned int, unsigned int);
using RuntimeGraphRelease = cudaError_t (CUDARTAPI *)(
    cudaGraph_t, cudaUserObject_t, unsigned int);

static_assert(std::is_same<decltype(&cudaUserObjectCreate), RuntimeCreate>::value,
              "Runtime create prototype ABI");
static_assert(std::is_same<decltype(&cudaUserObjectRetain), RuntimeObjectRef>::value,
              "Runtime retain prototype ABI");
static_assert(std::is_same<decltype(&cudaUserObjectRelease), RuntimeObjectRef>::value,
              "Runtime release prototype ABI");
static_assert(std::is_same<decltype(&cudaGraphRetainUserObject), RuntimeGraphRetain>::value,
              "Runtime graph retain prototype ABI");
static_assert(std::is_same<decltype(&cudaGraphReleaseUserObject), RuntimeGraphRelease>::value,
              "Runtime graph release prototype ABI");
static_assert(cudaUserObjectNoDestructorSync == 0x1,
              "Runtime user-object flag value");
static_assert(cudaGraphUserObjectMove == 0x1,
              "Runtime graph user-object flag value");

/* C++ callers must get the same documented default arguments as CUDA 12.9. */
cudaError_t runtime_user_object_default_args_compile_probe(
    cudaGraph_t graph, cudaUserObject_t object)
{
    cudaError_t result = cudaUserObjectRetain(object);
    if (result != cudaSuccess)
        return result;
    result = cudaGraphRetainUserObject(graph, object);
    if (result != cudaSuccess)
        return result;
    result = cudaGraphReleaseUserObject(graph, object);
    if (result != cudaSuccess)
        return result;
    return cudaUserObjectRelease(object);
}
