#ifndef NVK_CUDNN_POINTWISE_INTERNAL_H
#define NVK_CUDNN_POINTWISE_INTERNAL_H

#include "cuda_subset.h"
#include "include/cudnn.h"
#include "kernels/cudnn/pointwise_abi.h"

#include <stdbool.h>

cudnnStatus_t nvk_cudnn_pointwise_prepare(bool strided, bool host_value,
                                         bool safe_softmax);
cudnnStatus_t nvk_cudnn_pointwise_execute(nvk_cudnn_pointwise_params *params,
                                        bool strided, cudaStream_t stream);
cudnnStatus_t nvk_cudnn_pointwise_predicate_prepare(void);
cudnnStatus_t nvk_cudnn_pointwise_predicate_execute(
    nvk_cudnn_pointwise_predicate_params *params, cudaStream_t stream);
cudnnStatus_t nvk_cudnn_rng_bernoulli_prepare(void);
cudnnStatus_t nvk_cudnn_rng_bernoulli_execute(
    nvk_cudnn_rng_bernoulli_params *params, cudaStream_t stream);

#endif
