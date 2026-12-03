#include <cusolverDn.h>

/* Prototype compatibility fixture transcribed from NVIDIA CUDA 12.9 cuSOLVER
 * dense API documentation, sections sytrf and Xsytrs. */
typedef cusolverStatus_t (*sytrf_buffer_s)(cusolverDnHandle_t, int, float *, int, int *);
typedef cusolverStatus_t (*sytrf_buffer_d)(cusolverDnHandle_t, int, double *, int, int *);
typedef cusolverStatus_t (*sytrf_buffer_c)(cusolverDnHandle_t, int, cuComplex *, int, int *);
typedef cusolverStatus_t (*sytrf_buffer_z)(cusolverDnHandle_t, int, cuDoubleComplex *, int, int *);
typedef cusolverStatus_t (*sytrf_s)(cusolverDnHandle_t, cublasFillMode_t, int, float *, int,
                                    int *, float *, int, int *);
typedef cusolverStatus_t (*sytrf_d)(cusolverDnHandle_t, cublasFillMode_t, int, double *, int,
                                    int *, double *, int, int *);
typedef cusolverStatus_t (*sytrf_c)(cusolverDnHandle_t, cublasFillMode_t, int, cuComplex *, int,
                                    int *, cuComplex *, int, int *);
typedef cusolverStatus_t (*sytrf_z)(cusolverDnHandle_t, cublasFillMode_t, int,
                                    cuDoubleComplex *, int, int *, cuDoubleComplex *, int, int *);
typedef cusolverStatus_t (*xsytrs_buffer)(
    cusolverDnHandle_t, cublasFillMode_t, int64_t, int64_t, cudaDataType,
    const void *, int64_t, const int64_t *, cudaDataType, void *, int64_t, size_t *, size_t *);
typedef cusolverStatus_t (*xsytrs)(
    cusolverDnHandle_t, cublasFillMode_t, int64_t, int64_t, cudaDataType,
    const void *, int64_t, const int64_t *, cudaDataType, void *, int64_t,
    void *, size_t, void *, size_t, int *);

_Static_assert(_Generic(&cusolverDnSsytrf_bufferSize, sytrf_buffer_s: 1, default: 0), "S bufferSize ABI");
_Static_assert(_Generic(&cusolverDnDsytrf_bufferSize, sytrf_buffer_d: 1, default: 0), "D bufferSize ABI");
_Static_assert(_Generic(&cusolverDnCsytrf_bufferSize, sytrf_buffer_c: 1, default: 0), "C bufferSize ABI");
_Static_assert(_Generic(&cusolverDnZsytrf_bufferSize, sytrf_buffer_z: 1, default: 0), "Z bufferSize ABI");
_Static_assert(_Generic(&cusolverDnSsytrf, sytrf_s: 1, default: 0), "S factor ABI");
_Static_assert(_Generic(&cusolverDnDsytrf, sytrf_d: 1, default: 0), "D factor ABI");
_Static_assert(_Generic(&cusolverDnCsytrf, sytrf_c: 1, default: 0), "C factor ABI");
_Static_assert(_Generic(&cusolverDnZsytrf, sytrf_z: 1, default: 0), "Z factor ABI");
_Static_assert(_Generic(&cusolverDnXsytrs_bufferSize, xsytrs_buffer: 1, default: 0), "Xsytrs buffer ABI");
_Static_assert(_Generic(&cusolverDnXsytrs, xsytrs: 1, default: 0), "Xsytrs ABI");

int nvk_cusolver_sytrf_abi_fixture(void) { return 0; }
