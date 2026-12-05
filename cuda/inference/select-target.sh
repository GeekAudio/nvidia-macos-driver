#!/bin/bash

select_inference_target() {
    local root=$1 renderer_override=${2:-} sm profile renderer policy probe failures=''
    for sm in sm_86 sm_120; do
        profile="$root/targets/$sm"
        [[ -d $profile ]] || continue
        policy=$(cat "$profile/renderer-policy") || return 1
        case "$policy" in
            bundled) renderer="$profile/renderer/libvulkan_nouveau.dylib" ;;
            system) renderer=/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib ;;
            *) printf 'Invalid NVK renderer policy for %s\n' "$sm" >&2; return 1 ;;
        esac
        renderer=${renderer_override:-$renderer}
        if [[ ! -f $renderer ]]; then
            failures="$failures${sm}: renderer missing at $renderer"$'\n'
            continue
        fi
        if probe=$(
            unset DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH DYLD_INSERT_LIBRARIES
            CUDA_VK_ICD_LIBRARY="$renderer" "$profile/bin/vector_add" --probe-target 2>&1
        ) && grep -qxF "CUDA target: $sm" <<< "$probe"; then
            INFERENCE_SM=$sm
            INFERENCE_PROFILE=$profile
            INFERENCE_RENDERER=$renderer
            return 0
        fi
        failures="$failures${sm}: $probe"$'\n'
    done
    printf 'No compatible CUDA target with a working NVK renderer was found.\n%s' "$failures" >&2
    return 1
}
