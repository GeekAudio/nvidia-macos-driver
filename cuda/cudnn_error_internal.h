#ifndef NVK_CUDNN_ERROR_INTERNAL_H
#define NVK_CUDNN_ERROR_INTERNAL_H

#include "include/cudnn.h"

/* Record the most recent failing cuDNN API operation for the calling thread.
 * A successful status leaves any pending diagnostic unchanged. */
void nvk_cudnn_error_record(cudnnStatus_t status, const char *operation,
                            const char *detail);

#endif
