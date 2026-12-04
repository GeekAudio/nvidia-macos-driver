#ifndef NVK_CUPTI_SUBSET_RESULT_H
#define NVK_CUPTI_SUBSET_RESULT_H

#ifdef _WIN32
#define CUPTIAPI __stdcall
#else
#define CUPTIAPI
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Result values used by the public Activity subset and its buffer iterator. */
typedef enum {
    CUPTI_SUCCESS = 0,
    CUPTI_ERROR_INVALID_PARAMETER = 1,
    CUPTI_ERROR_INVALID_OPERATION = 7,
    CUPTI_ERROR_OUT_OF_MEMORY = 8,
    CUPTI_ERROR_PARAMETER_SIZE_NOT_SUFFICIENT = 10,
    CUPTI_ERROR_MAX_LIMIT_REACHED = 12,
    CUPTI_ERROR_NOT_COMPATIBLE = 14,
    CUPTI_ERROR_NOT_INITIALIZED = 15,
    CUPTI_ERROR_INVALID_KIND = 21,
    CUPTI_ERROR_UNKNOWN = 999
} CUptiResult;

CUptiResult CUPTIAPI cuptiGetResultString(CUptiResult result, const char **str);

#ifdef __cplusplus
}
#endif

#endif
