#include <cudnn.h>

typedef cudnnStatus_t(CUDNNWINAPI *st_create_signature)(
    cudnnSpatialTransformerDescriptor_t *);
typedef cudnnStatus_t(CUDNNWINAPI *st_set_signature)(
    cudnnSpatialTransformerDescriptor_t, cudnnSamplerType_t, cudnnDataType_t,
    int, const int *);
typedef cudnnStatus_t(CUDNNWINAPI *st_destroy_signature)(
    cudnnSpatialTransformerDescriptor_t);
typedef cudnnStatus_t(CUDNNWINAPI *st_grid_forward_signature)(
    cudnnHandle_t, const cudnnSpatialTransformerDescriptor_t, const void *,
    void *);
typedef cudnnStatus_t(CUDNNWINAPI *st_grid_backward_signature)(
    cudnnHandle_t, const cudnnSpatialTransformerDescriptor_t, const void *,
    void *);
typedef cudnnStatus_t(CUDNNWINAPI *st_sampler_forward_signature)(
    cudnnHandle_t, cudnnSpatialTransformerDescriptor_t, const void *,
    const cudnnTensorDescriptor_t, const void *, const void *, const void *,
    cudnnTensorDescriptor_t, void *);
typedef cudnnStatus_t(CUDNNWINAPI *st_sampler_backward_signature)(
    cudnnHandle_t, cudnnSpatialTransformerDescriptor_t, const void *,
    const cudnnTensorDescriptor_t, const void *, const void *,
    const cudnnTensorDescriptor_t, void *, const void *,
    const cudnnTensorDescriptor_t, const void *, const void *, const void *,
    void *);

/* The local compatibility header intentionally omits CUDNN_VERSION. */
_Static_assert(_Generic(&cudnnCreateSpatialTransformerDescriptor,
                        st_create_signature: 1, default: 0),
               "official create signature");
_Static_assert(_Generic(&cudnnSetSpatialTransformerNdDescriptor,
                        st_set_signature: 1, default: 0),
               "official set signature");
_Static_assert(_Generic(&cudnnDestroySpatialTransformerDescriptor,
                        st_destroy_signature: 1, default: 0),
               "official destroy signature");
_Static_assert(_Generic(&cudnnSpatialTfGridGeneratorForward,
                        st_grid_forward_signature: 1, default: 0),
               "official grid forward signature");
_Static_assert(_Generic(&cudnnSpatialTfGridGeneratorBackward,
                        st_grid_backward_signature: 1, default: 0),
               "official grid backward signature");
_Static_assert(_Generic(&cudnnSpatialTfSamplerForward,
                        st_sampler_forward_signature: 1, default: 0),
               "official sampler forward signature");
_Static_assert(_Generic(&cudnnSpatialTfSamplerBackward,
                        st_sampler_backward_signature: 1, default: 0),
               "official sampler backward signature");
