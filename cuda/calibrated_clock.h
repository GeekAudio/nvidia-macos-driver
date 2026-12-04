#ifndef NVK_CALIBRATED_CLOCK_H
#define NVK_CALIBRATED_CLOCK_H

#include <vulkan/vulkan.h>

#include <stdbool.h>
#include <stdint.h>

enum nvk_calibrated_clock_extension {
  NVK_CALIBRATED_CLOCK_EXTENSION_NONE = 0,
  NVK_CALIBRATED_CLOCK_EXTENSION_KHR,
  NVK_CALIBRATED_CLOCK_EXTENSION_EXT,
};

enum nvk_calibrated_clock_status {
  NVK_CALIBRATED_CLOCK_READY = 0,
  NVK_CALIBRATED_CLOCK_EXTENSION_DISABLED,
  NVK_CALIBRATED_CLOCK_QUERY_FUNCTION_MISSING,
  NVK_CALIBRATED_CLOCK_DOMAIN_QUERY_FAILED,
  NVK_CALIBRATED_CLOCK_HOST_DOMAIN_MISSING,
  NVK_CALIBRATED_CLOCK_DEVICE_FUNCTION_MISSING,
  NVK_CALIBRATED_CLOCK_INVALID_SAMPLE,
  NVK_CALIBRATED_CLOCK_EVENT_OUTSIDE_WINDOW,
};

typedef PFN_vkVoidFunction (VKAPI_PTR *nvk_get_instance_proc_addr_fn)(
    VkInstance instance, const char *name);
typedef PFN_vkVoidFunction (VKAPI_PTR *nvk_get_device_proc_addr_fn)(
    VkDevice device, const char *name);

struct nvk_calibrated_clock {
  enum nvk_calibrated_clock_extension extension;
  enum nvk_calibrated_clock_status status;
  PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR query_domains;
  PFN_vkGetCalibratedTimestampsKHR get_calibrated_timestamps;
  VkTimeDomainKHR host_domain;
};

struct nvk_calibrated_clock_sample {
  uint64_t device_ticks;
  uint64_t host_monotonic_ns;
  uint64_t max_deviation_ns;
};

struct nvk_calibrated_clock_map {
  struct nvk_calibrated_clock_sample first;
  uint64_t device_span_ticks;
  uint32_t valid_bits;
  long double host_ns_per_device_tick;
  long double nominal_timestamp_period_ns;
  uint64_t error_bound_ns;
};

enum nvk_calibrated_clock_status nvk_calibrated_clock_probe_host_domain(
    struct nvk_calibrated_clock *clock,
    enum nvk_calibrated_clock_extension extension,
    VkInstance instance, VkPhysicalDevice physical_device,
    nvk_get_instance_proc_addr_fn get_instance_proc_addr);

enum nvk_calibrated_clock_status nvk_calibrated_clock_load_device_function(
    struct nvk_calibrated_clock *clock, VkDevice device,
    nvk_get_device_proc_addr_fn get_device_proc_addr);

enum nvk_calibrated_clock_status nvk_calibrated_clock_take_sample(
    const struct nvk_calibrated_clock *clock, VkDevice device,
    struct nvk_calibrated_clock_sample *sample);

bool nvk_calibrated_clock_build_map(
    const struct nvk_calibrated_clock_sample *first,
    const struct nvk_calibrated_clock_sample *second,
    uint32_t valid_bits, long double timestamp_period_ns,
    struct nvk_calibrated_clock_map *map);

enum nvk_calibrated_clock_status nvk_calibrated_clock_to_host_ns(
    const struct nvk_calibrated_clock_map *map, uint64_t device_ticks,
    uint64_t *host_monotonic_ns, uint64_t *error_bound_ns);

#endif
