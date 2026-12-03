#include <cudnn.h>
#if !defined(CUDNN_VERSION) || CUDNN_VERSION != 92801
#error "FusedOps ABI fixture requires official cuDNN 9.28.1 headers"
#endif
#if defined(__has_include)
#if __has_include(<cudnn_cnn.h>)
#include <cudnn_cnn.h>
#endif
#endif

typedef cudnnStatus_t(CUDNNWINAPI *create_const_pack_fn)(
    cudnnFusedOpsConstParamPack_t *, cudnnFusedOps_t);
typedef cudnnStatus_t(CUDNNWINAPI *destroy_const_pack_fn)(
    cudnnFusedOpsConstParamPack_t);
typedef cudnnStatus_t(CUDNNWINAPI *set_const_attribute_fn)(
    cudnnFusedOpsConstParamPack_t, cudnnFusedOpsConstParamLabel_t,
    const void *);
typedef cudnnStatus_t(CUDNNWINAPI *get_const_attribute_fn)(
    const cudnnFusedOpsConstParamPack_t, cudnnFusedOpsConstParamLabel_t,
    void *, int *);
typedef cudnnStatus_t(CUDNNWINAPI *create_plan_fn)(
    cudnnFusedOpsPlan_t *, cudnnFusedOps_t);
typedef cudnnStatus_t(CUDNNWINAPI *destroy_plan_fn)(cudnnFusedOpsPlan_t);
typedef cudnnStatus_t(CUDNNWINAPI *make_plan_fn)(
    cudnnHandle_t, cudnnFusedOpsPlan_t, const cudnnFusedOpsConstParamPack_t,
    size_t *);
typedef cudnnStatus_t(CUDNNWINAPI *create_variant_pack_fn)(
    cudnnFusedOpsVariantParamPack_t *, cudnnFusedOps_t);
typedef cudnnStatus_t(CUDNNWINAPI *destroy_variant_pack_fn)(
    cudnnFusedOpsVariantParamPack_t);
typedef cudnnStatus_t(CUDNNWINAPI *set_variant_attribute_fn)(
    cudnnFusedOpsVariantParamPack_t, cudnnFusedOpsVariantParamLabel_t,
    void *);
typedef cudnnStatus_t(CUDNNWINAPI *get_variant_attribute_fn)(
    const cudnnFusedOpsVariantParamPack_t,
    cudnnFusedOpsVariantParamLabel_t, void *);
typedef cudnnStatus_t(CUDNNWINAPI *execute_fn)(
    cudnnHandle_t, const cudnnFusedOpsPlan_t,
    cudnnFusedOpsVariantParamPack_t);

_Static_assert(CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE == 3,
               "cuDNN fused op enum ABI");
_Static_assert(CUDNN_PARAM_BN_MODE == 2,
               "cuDNN BN mode attribute enum ABI");
_Static_assert(CUDNN_PARAM_BN_EQSCALEBIAS_DESC == 3,
               "cuDNN equivalent scale/bias descriptor enum ABI");
_Static_assert(CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER == 4,
               "cuDNN equivalent scale placeholder enum ABI");
_Static_assert(CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER == 5,
               "cuDNN equivalent bias placeholder enum ABI");
_Static_assert(CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC == 19,
               "cuDNN constant attribute enum ABI");
_Static_assert(CUDNN_PARAM_BN_SCALE_PLACEHOLDER == 20,
               "cuDNN scale placeholder enum ABI");
_Static_assert(CUDNN_PARAM_BN_BIAS_PLACEHOLDER == 21,
               "cuDNN bias placeholder enum ABI");
_Static_assert(CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER == 24,
               "cuDNN running mean placeholder enum ABI");
_Static_assert(CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER == 25,
               "cuDNN constant attribute enum ABI");
_Static_assert(CUDNN_PTR_NULL == 0 && CUDNN_PTR_ELEM_ALIGNED == 1,
               "cuDNN pointer placeholder enum ABI");
_Static_assert(CUDNN_PTR_BN_EQSCALE == 1 && CUDNN_PTR_BN_EQBIAS == 2,
               "cuDNN output pointer enum ABI");
_Static_assert(CUDNN_PTR_BN_SCALE == 10 && CUDNN_PTR_BN_BIAS == 11,
               "cuDNN input pointer enum ABI");
_Static_assert(CUDNN_PTR_BN_RUNNING_MEAN == 14,
               "cuDNN running mean pointer enum ABI");
_Static_assert(CUDNN_PTR_BN_RUNNING_VAR == 15,
               "cuDNN variant pointer enum ABI");
_Static_assert(CUDNN_SCALAR_DOUBLE_BN_EPSILON == 103,
               "cuDNN variant scalar enum ABI");
_Static_assert(sizeof(cudnnFusedOpsConstParamPack_t) == sizeof(void *) &&
                   sizeof(cudnnFusedOpsPlan_t) == sizeof(void *) &&
                   sizeof(cudnnFusedOpsVariantParamPack_t) == sizeof(void *),
               "cuDNN FusedOps opaque handle ABI");

static create_const_pack_fn const create_const_pack =
    cudnnCreateFusedOpsConstParamPack;
static destroy_const_pack_fn const destroy_const_pack =
    cudnnDestroyFusedOpsConstParamPack;
static set_const_attribute_fn const set_const_attribute =
    cudnnSetFusedOpsConstParamPackAttribute;
static get_const_attribute_fn const get_const_attribute =
    cudnnGetFusedOpsConstParamPackAttribute;
static create_plan_fn const create_plan = cudnnCreateFusedOpsPlan;
static destroy_plan_fn const destroy_plan = cudnnDestroyFusedOpsPlan;
static make_plan_fn const make_plan = cudnnMakeFusedOpsPlan;
static create_variant_pack_fn const create_variant_pack =
    cudnnCreateFusedOpsVariantParamPack;
static destroy_variant_pack_fn const destroy_variant_pack =
    cudnnDestroyFusedOpsVariantParamPack;
static set_variant_attribute_fn const set_variant_attribute =
    cudnnSetFusedOpsVariantParamPackAttribute;
static get_variant_attribute_fn const get_variant_attribute =
    cudnnGetFusedOpsVariantParamPackAttribute;
static execute_fn const execute = cudnnFusedOpsExecute;

void cudnn_legacy_fusedops_official_abi_fixture(void) {
  (void)create_const_pack;
  (void)destroy_const_pack;
  (void)set_const_attribute;
  (void)get_const_attribute;
  (void)create_plan;
  (void)destroy_plan;
  (void)make_plan;
  (void)create_variant_pack;
  (void)destroy_variant_pack;
  (void)set_variant_attribute;
  (void)get_variant_attribute;
  (void)execute;
}
