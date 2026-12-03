#include <cuda.h>
#include <cuda_runtime_api.h>

typedef CUresult (*driver_record_event_setter_fn)(
    CUgraphExec, CUgraphNode, CUevent);
typedef CUresult (*driver_wait_event_setter_fn)(
    CUgraphExec, CUgraphNode, CUevent);
typedef cudaError_t (CUDARTAPI *runtime_record_event_setter_fn)(
    cudaGraphExec_t, cudaGraphNode_t, cudaEvent_t);
typedef cudaError_t (CUDARTAPI *runtime_wait_event_setter_fn)(
    cudaGraphExec_t, cudaGraphNode_t, cudaEvent_t);

_Static_assert(_Generic(&cuGraphExecEventRecordNodeSetEvent,
                        driver_record_event_setter_fn: 1,
                        default: 0),
               "CUDA Driver record-event setter ABI");
_Static_assert(_Generic(&cuGraphExecEventWaitNodeSetEvent,
                        driver_wait_event_setter_fn: 1,
                        default: 0),
               "CUDA Driver wait-event setter ABI");
_Static_assert(_Generic(&cudaGraphExecEventRecordNodeSetEvent,
                        runtime_record_event_setter_fn: 1,
                        default: 0),
               "CUDA Runtime record-event setter ABI");
_Static_assert(_Generic(&cudaGraphExecEventWaitNodeSetEvent,
                        runtime_wait_event_setter_fn: 1,
                        default: 0),
               "CUDA Runtime wait-event setter ABI");

int main(void)
{
    return 0;
}
