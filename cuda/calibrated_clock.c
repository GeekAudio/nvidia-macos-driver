#include "calibrated_clock.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

enum {
  DOMAIN_QUERY_ATTEMPTS = 3,
};

static const char *query_domains_name(
    enum nvk_calibrated_clock_extension extension) {
  switch (extension) {
  case NVK_CALIBRATED_CLOCK_EXTENSION_KHR:
    return "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR";
  case NVK_CALIBRATED_CLOCK_EXTENSION_EXT:
    return "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT";
  default:
    return NULL;
  }
}

static const char *calibrated_timestamps_name(
    enum nvk_calibrated_clock_extension extension) {
  switch (extension) {
  case NVK_CALIBRATED_CLOCK_EXTENSION_KHR:
    return "vkGetCalibratedTimestampsKHR";
  case NVK_CALIBRATED_CLOCK_EXTENSION_EXT:
    return "vkGetCalibratedTimestampsEXT";
  default:
    return NULL;
  }
}

static bool has_time_domain(const VkTimeDomainKHR *domains, uint32_t count,
                            VkTimeDomainKHR requested) {
  for (uint32_t index = 0; index < count; ++index)
    if (domains[index] == requested)
      return true;
  return false;
}

enum nvk_calibrated_clock_status nvk_calibrated_clock_probe_host_domain(
    struct nvk_calibrated_clock *clock,
    enum nvk_calibrated_clock_extension extension,
    VkInstance instance, VkPhysicalDevice physical_device,
    nvk_get_instance_proc_addr_fn get_instance_proc_addr) {
  if (!clock)
    return NVK_CALIBRATED_CLOCK_DOMAIN_QUERY_FAILED;

  memset(clock, 0, sizeof(*clock));
  clock->extension = extension;
  if (extension == NVK_CALIBRATED_CLOCK_EXTENSION_NONE) {
    clock->status = NVK_CALIBRATED_CLOCK_EXTENSION_DISABLED;
    return clock->status;
  }
  if (!instance || !physical_device) {
    clock->status = NVK_CALIBRATED_CLOCK_DOMAIN_QUERY_FAILED;
    return clock->status;
  }
  if (!get_instance_proc_addr) {
    clock->status = NVK_CALIBRATED_CLOCK_QUERY_FUNCTION_MISSING;
    return clock->status;
  }

  const char *name = query_domains_name(extension);
  clock->query_domains = (PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR)
      get_instance_proc_addr(instance, name);
  if (!clock->query_domains) {
    clock->status = NVK_CALIBRATED_CLOCK_QUERY_FUNCTION_MISSING;
    return clock->status;
  }

  for (unsigned int attempt = 0; attempt < DOMAIN_QUERY_ATTEMPTS; ++attempt) {
    uint32_t count = 0;
    VkResult result = clock->query_domains(physical_device, &count, NULL);
    if (result != VK_SUCCESS || count == 0) {
      clock->status = NVK_CALIBRATED_CLOCK_DOMAIN_QUERY_FAILED;
      return clock->status;
    }
    if ((size_t)count > SIZE_MAX / sizeof(VkTimeDomainKHR)) {
      clock->status = NVK_CALIBRATED_CLOCK_DOMAIN_QUERY_FAILED;
      return clock->status;
    }

    VkTimeDomainKHR *domains = calloc(count, sizeof(*domains));
    if (!domains) {
      clock->status = NVK_CALIBRATED_CLOCK_DOMAIN_QUERY_FAILED;
      return clock->status;
    }
    uint32_t written = count;
    result = clock->query_domains(physical_device, &written, domains);
    if (result == VK_INCOMPLETE) {
      free(domains);
      continue;
    }
    if (result != VK_SUCCESS || written > count) {
      free(domains);
      clock->status = NVK_CALIBRATED_CLOCK_DOMAIN_QUERY_FAILED;
      return clock->status;
    }

    const bool monotonic = has_time_domain(
        domains, written, VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR);
    free(domains);
    if (!monotonic) {
      clock->status = NVK_CALIBRATED_CLOCK_HOST_DOMAIN_MISSING;
      return clock->status;
    }

    clock->host_domain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;
    clock->status = NVK_CALIBRATED_CLOCK_READY;
    return clock->status;
  }

  clock->status = NVK_CALIBRATED_CLOCK_DOMAIN_QUERY_FAILED;
  return clock->status;
}

enum nvk_calibrated_clock_status nvk_calibrated_clock_load_device_function(
    struct nvk_calibrated_clock *clock, VkDevice device,
    nvk_get_device_proc_addr_fn get_device_proc_addr) {
  if (!clock || clock->status != NVK_CALIBRATED_CLOCK_READY)
    return clock ? clock->status : NVK_CALIBRATED_CLOCK_DEVICE_FUNCTION_MISSING;
  if (!device || !get_device_proc_addr) {
    clock->status = NVK_CALIBRATED_CLOCK_DEVICE_FUNCTION_MISSING;
    return clock->status;
  }

  const char *name = calibrated_timestamps_name(clock->extension);
  clock->get_calibrated_timestamps =
      (PFN_vkGetCalibratedTimestampsKHR)
          get_device_proc_addr(device, name);
  if (!clock->get_calibrated_timestamps)
    clock->status = NVK_CALIBRATED_CLOCK_DEVICE_FUNCTION_MISSING;
  return clock->status;
}

enum nvk_calibrated_clock_status nvk_calibrated_clock_take_sample(
    const struct nvk_calibrated_clock *clock, VkDevice device,
    struct nvk_calibrated_clock_sample *sample) {
  if (!clock || clock->status != NVK_CALIBRATED_CLOCK_READY ||
      !clock->get_calibrated_timestamps || !device || !sample)
    return clock ? clock->status : NVK_CALIBRATED_CLOCK_INVALID_SAMPLE;

  const VkCalibratedTimestampInfoKHR domains[2] = {
      {
          .sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR,
          .timeDomain = VK_TIME_DOMAIN_DEVICE_KHR,
      },
      {
          .sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR,
          .timeDomain = clock->host_domain,
      },
  };
  uint64_t timestamps[2] = {0, 0};
  uint64_t max_deviation_ns = 0;
  VkResult result = clock->get_calibrated_timestamps(
      device, 2, domains, timestamps, &max_deviation_ns);
  if (result != VK_SUCCESS)
    return NVK_CALIBRATED_CLOCK_INVALID_SAMPLE;

  *sample = (struct nvk_calibrated_clock_sample) {
      .device_ticks = timestamps[0],
      .host_monotonic_ns = timestamps[1],
      .max_deviation_ns = max_deviation_ns,
  };
  return NVK_CALIBRATED_CLOCK_READY;
}

static bool forward_device_delta(uint64_t first, uint64_t second,
                                 uint32_t valid_bits, uint64_t *delta) {
  if (!delta || valid_bits == 0 || valid_bits > 64)
    return false;
  if (valid_bits == 64) {
    *delta = second - first;
    return *delta != 0 && *delta <= INT64_MAX;
  }

  uint64_t mask = (UINT64_C(1) << valid_bits) - 1;
  uint64_t span = (second - first) & mask;
  uint64_t half_wrap = (UINT64_C(1) << (valid_bits - 1));
  if (span == 0 || span >= half_wrap)
    return false;
  *delta = span;
  return true;
}

bool nvk_calibrated_clock_build_map(
    const struct nvk_calibrated_clock_sample *first,
    const struct nvk_calibrated_clock_sample *second,
    uint32_t valid_bits, long double timestamp_period_ns,
    struct nvk_calibrated_clock_map *map) {
  if (!first || !second || !map || valid_bits == 0 || valid_bits > 64 ||
      !isfinite(timestamp_period_ns) || timestamp_period_ns <= 0.0L ||
      second->host_monotonic_ns <= first->host_monotonic_ns)
    return false;

  uint64_t device_span = 0;
  if (!forward_device_delta(first->device_ticks, second->device_ticks,
                            valid_bits, &device_span))
    return false;

  uint64_t host_span =
      second->host_monotonic_ns - first->host_monotonic_ns;
  if (first->max_deviation_ns > UINT64_MAX - second->max_deviation_ns ||
      host_span <= first->max_deviation_ns + second->max_deviation_ns)
    return false;

  long double rate =
      (long double)host_span / (long double)device_span;
  if (!isfinite(rate) || rate <= 0.0L)
    return false;

  *map = (struct nvk_calibrated_clock_map) {
      .first = *first,
      .device_span_ticks = device_span,
      .valid_bits = valid_bits,
      .host_ns_per_device_tick = rate,
      .nominal_timestamp_period_ns = timestamp_period_ns,
      .error_bound_ns = first->max_deviation_ns + second->max_deviation_ns,
  };
  return true;
}

enum nvk_calibrated_clock_status nvk_calibrated_clock_to_host_ns(
    const struct nvk_calibrated_clock_map *map, uint64_t device_ticks,
    uint64_t *host_monotonic_ns, uint64_t *error_bound_ns) {
  if (!map || !host_monotonic_ns || !error_bound_ns ||
      map->valid_bits == 0 || map->valid_bits > 64 ||
      map->device_span_ticks == 0 ||
      !isfinite(map->host_ns_per_device_tick) ||
      map->host_ns_per_device_tick <= 0.0L)
    return NVK_CALIBRATED_CLOCK_INVALID_SAMPLE;

  uint64_t event_delta = 0;
  if (!forward_device_delta(map->first.device_ticks, device_ticks,
                            map->valid_bits, &event_delta) ||
      event_delta > map->device_span_ticks)
    return NVK_CALIBRATED_CLOCK_EVENT_OUTSIDE_WINDOW;

  long double host_value = (long double)map->first.host_monotonic_ns +
      (long double)event_delta * map->host_ns_per_device_tick;
  if (!isfinite(host_value) || host_value < 0.0L ||
      host_value > (long double)UINT64_MAX)
    return NVK_CALIBRATED_CLOCK_INVALID_SAMPLE;

  long double whole_ns = floorl(host_value);
  uint64_t rounded_ns = (uint64_t)whole_ns;
  if (host_value - whole_ns >= 0.5L && rounded_ns < UINT64_MAX)
    rounded_ns++;
  *host_monotonic_ns = rounded_ns;
  *error_bound_ns = map->error_bound_ns;
  return NVK_CALIBRATED_CLOCK_READY;
}
