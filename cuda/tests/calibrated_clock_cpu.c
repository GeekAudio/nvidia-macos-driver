#include "calibrated_clock.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(VkCalibratedTimestampInfoEXT) ==
                   sizeof(VkCalibratedTimestampInfoKHR),
               "KHR and EXT timestamp info aliases must match");
_Static_assert(VK_TIME_DOMAIN_CLOCK_MONOTONIC_EXT ==
                   VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR,
               "KHR and EXT monotonic domain values must match");

static VkTimeDomainKHR fake_domains[4];
static uint32_t fake_domain_count;
static struct nvk_calibrated_clock_sample fake_sample;
static unsigned int query_calls;
static unsigned int sample_calls;
static bool fail_device_resolve;
static char last_instance_function[80];
static char last_device_function[80];

static VkResult VKAPI_CALL fake_query_domains(
    VkPhysicalDevice physical_device, uint32_t *count,
    VkTimeDomainKHR *domains) {
  (void)physical_device;
  query_calls++;
  if (!domains) {
    *count = fake_domain_count;
    return VK_SUCCESS;
  }
  if (*count < fake_domain_count) {
    *count = fake_domain_count;
    return VK_INCOMPLETE;
  }
  memcpy(domains, fake_domains,
         fake_domain_count * sizeof(*fake_domains));
  *count = fake_domain_count;
  return VK_SUCCESS;
}

static VkResult VKAPI_CALL fake_calibrated_timestamps(
    VkDevice device, uint32_t count,
    const VkCalibratedTimestampInfoKHR *domains, uint64_t *timestamps,
    uint64_t *max_deviation) {
  (void)device;
  if (count != 2 ||
      domains[0].timeDomain != VK_TIME_DOMAIN_DEVICE_KHR ||
      domains[1].timeDomain != VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR)
    return VK_ERROR_INITIALIZATION_FAILED;
  timestamps[0] = fake_sample.device_ticks;
  timestamps[1] = fake_sample.host_monotonic_ns;
  *max_deviation = fake_sample.max_deviation_ns;
  sample_calls++;
  return VK_SUCCESS;
}

static PFN_vkVoidFunction VKAPI_CALL fake_instance_proc_addr(
    VkInstance instance, const char *name) {
  (void)instance;
  snprintf(last_instance_function, sizeof(last_instance_function), "%s",
           name);
  if (strcmp(name, "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR") == 0 ||
      strcmp(name, "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT") == 0)
    return (PFN_vkVoidFunction)fake_query_domains;
  return NULL;
}

static PFN_vkVoidFunction VKAPI_CALL fake_device_proc_addr(
    VkDevice device, const char *name) {
  (void)device;
  snprintf(last_device_function, sizeof(last_device_function), "%s", name);
  if (fail_device_resolve)
    return NULL;
  if (strcmp(name, "vkGetCalibratedTimestampsKHR") == 0 ||
      strcmp(name, "vkGetCalibratedTimestampsEXT") == 0)
    return (PFN_vkVoidFunction)fake_calibrated_timestamps;
  return NULL;
}

static int check(bool condition, const char *message) {
  if (!condition) {
    fprintf(stderr, "FAIL %s\n", message);
    return 0;
  }
  return 1;
}

static int test_host_domain_probe(void) {
  struct nvk_calibrated_clock clock;
  VkInstance instance = (VkInstance)(uintptr_t)1;
  VkPhysicalDevice physical_device = (VkPhysicalDevice)(uintptr_t)2;

  if (!check(nvk_calibrated_clock_probe_host_domain(
                 &clock, NVK_CALIBRATED_CLOCK_EXTENSION_NONE, instance,
                 physical_device, fake_instance_proc_addr) ==
                 NVK_CALIBRATED_CLOCK_EXTENSION_DISABLED,
             "disabled extension is reported explicitly"))
    return 0;

  if (!check(nvk_calibrated_clock_probe_host_domain(
                 &clock, NVK_CALIBRATED_CLOCK_EXTENSION_KHR, instance,
                 physical_device, NULL) ==
                 NVK_CALIBRATED_CLOCK_QUERY_FUNCTION_MISSING,
             "missing KHR query function is reported"))
    return 0;

  fake_domain_count = 2;
  fake_domains[0] = VK_TIME_DOMAIN_DEVICE_KHR;
  fake_domains[1] = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;
  query_calls = 0;
  if (!check(nvk_calibrated_clock_probe_host_domain(
                 &clock, NVK_CALIBRATED_CLOCK_EXTENSION_KHR, instance,
                 physical_device, fake_instance_proc_addr) ==
                 NVK_CALIBRATED_CLOCK_READY &&
                 clock.host_domain == VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR &&
                 query_calls == 2 &&
                 strcmp(last_instance_function,
                        "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR") == 0,
             "KHR extension selects the advertised monotonic host domain"))
    return 0;

  fake_domains[1] = VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR;
  if (!check(nvk_calibrated_clock_probe_host_domain(
                 &clock, NVK_CALIBRATED_CLOCK_EXTENSION_EXT, instance,
                 physical_device, fake_instance_proc_addr) ==
                 NVK_CALIBRATED_CLOCK_HOST_DOMAIN_MISSING,
             "EXT extension without CLOCK_MONOTONIC stays unavailable"))
    return 0;

  fake_domains[1] = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;
  fail_device_resolve = true;
  if (!check(nvk_calibrated_clock_probe_host_domain(
                 &clock, NVK_CALIBRATED_CLOCK_EXTENSION_EXT, instance,
                 physical_device, fake_instance_proc_addr) ==
                 NVK_CALIBRATED_CLOCK_READY &&
                 nvk_calibrated_clock_load_device_function(
                     &clock, (VkDevice)(uintptr_t)3,
                     fake_device_proc_addr) ==
                     NVK_CALIBRATED_CLOCK_DEVICE_FUNCTION_MISSING,
             "missing device-side EXT function disables calibration"))
    return 0;
  fail_device_resolve = false;

  if (!check(nvk_calibrated_clock_probe_host_domain(
                 &clock, NVK_CALIBRATED_CLOCK_EXTENSION_EXT, instance,
                 physical_device, fake_instance_proc_addr) ==
                 NVK_CALIBRATED_CLOCK_READY &&
                 nvk_calibrated_clock_load_device_function(
                     &clock, (VkDevice)(uintptr_t)3,
                     fake_device_proc_addr) == NVK_CALIBRATED_CLOCK_READY,
             "EXT calibrated timestamps load with a monotonic domain"))
    return 0;
  if (!check(strcmp(last_instance_function,
                    "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT") == 0 &&
                 strcmp(last_device_function,
                        "vkGetCalibratedTimestampsEXT") == 0,
             "EXT dispatch resolves the EXT aliases"))
    return 0;

  fake_sample = (struct nvk_calibrated_clock_sample) {
      .device_ticks = 4096,
      .host_monotonic_ns = 8000000000ull,
      .max_deviation_ns = 13,
  };
  sample_calls = 0;
  struct nvk_calibrated_clock_sample captured = {0};
  if (!check(nvk_calibrated_clock_take_sample(
                 &clock, (VkDevice)(uintptr_t)3, &captured) ==
                 NVK_CALIBRATED_CLOCK_READY &&
                 sample_calls == 1 &&
                 captured.device_ticks == fake_sample.device_ticks &&
                 captured.host_monotonic_ns == fake_sample.host_monotonic_ns &&
                 captured.max_deviation_ns == fake_sample.max_deviation_ns,
             "sample request pairs device and CLOCK_MONOTONIC domains"))
    return 0;
  return 1;
}

static int test_calibrated_mapping(void) {
  struct nvk_calibrated_clock_sample first = {
      .device_ticks = 1000,
      .host_monotonic_ns = 10000000000ull,
      .max_deviation_ns = 5,
  };
  struct nvk_calibrated_clock_sample second = {
      .device_ticks = 1200,
      .host_monotonic_ns = 10000000210ull,
      .max_deviation_ns = 3,
  };
  struct nvk_calibrated_clock_map map;
  if (!check(nvk_calibrated_clock_build_map(
                 &first, &second, 64, 1.0L, &map),
             "two calibration pairs build a positive-rate map"))
    return 0;

  uint64_t host_ns = 0, error_ns = 0;
  if (!check(nvk_calibrated_clock_to_host_ns(
                 &map, 1100, &host_ns, &error_ns) ==
                 NVK_CALIBRATED_CLOCK_READY &&
                 host_ns == 10000000105ull && error_ns == 8,
             "interior device timestamps map to the same host domain"))
    return 0;

  if (!check(nvk_calibrated_clock_to_host_ns(
                 &map, 1300, &host_ns, &error_ns) ==
                 NVK_CALIBRATED_CLOCK_EVENT_OUTSIDE_WINDOW,
             "timestamps outside calibration window are rejected"))
    return 0;

  first.device_ticks = (UINT64_C(1) << 36) - 100;
  first.host_monotonic_ns = 20000000000ull;
  first.max_deviation_ns = 1;
  second.device_ticks = 100;
  second.host_monotonic_ns = 20000000200ull;
  second.max_deviation_ns = 1;
  if (!check(nvk_calibrated_clock_build_map(
                 &first, &second, 36, 1.0L, &map) &&
                 nvk_calibrated_clock_to_host_ns(
                     &map, 0, &host_ns, &error_ns) ==
                     NVK_CALIBRATED_CLOCK_READY &&
                 host_ns == 20000000100ull,
             "bounded modular wrap for Vulkan timestampValidBits is handled"))
    return 0;

  second.host_monotonic_ns = first.host_monotonic_ns + 2;
  first.max_deviation_ns = 2;
  second.max_deviation_ns = 1;
  if (!check(!nvk_calibrated_clock_build_map(
                 &first, &second, 36, 1.0L, &map),
             "overlapping calibration uncertainty rejects the map"))
    return 0;
  return 1;
}

int main(void) {
  if (!test_host_domain_probe() || !test_calibrated_mapping())
    return EXIT_FAILURE;
  puts("PASS calibrated Vulkan host-domain discovery and timestamp mapping");
  return EXIT_SUCCESS;
}
