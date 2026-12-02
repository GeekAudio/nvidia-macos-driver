#define _DARWIN_C_SOURCE 1
#define _XOPEN_SOURCE 700

#include "nvvm_locale.h"

#include "../../dlss/lnxlibc.h"

#include <errno.h>
#include <langinfo.h>
#include <locale.h>
#include <stddef.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <wchar.h>
#include <wctype.h>
#include <xlocale.h>

/*
 * CUDA 12.9 libNVVM is an x86_64 ELF built for glibc. Its private, statically
 * linked libstdc++ ctype<char> facet reads __locale_struct.__ctype_b directly.
 * Keep this compatibility object isolated to the compiler worker, and fail
 * closed for locale names/handles outside the C/POSIX locale.
 *
 * Field order is from glibc's x86_64 bits/types/__locale_t.h. It is not the
 * Darwin locale_t layout and must never be passed to Darwin locale functions.
 */
#define NVK_GLIBC_LOCALE_CATEGORIES 13u
#define NVK_GLIBC_LC_ALL_INDEX 6u
#define NVK_GLIBC_LC_ALL_BIT (UINT32_C(1) << NVK_GLIBC_LC_ALL_INDEX)
#define NVK_GLIBC_CATEGORY_BITS \
    (((UINT32_C(1) << NVK_GLIBC_LOCALE_CATEGORIES) - 1u) & \
     ~NVK_GLIBC_LC_ALL_BIT)
#define NVK_GLIBC_CODESET_ITEM 14

struct nvk_glibc_locale_data;

struct nvk_glibc_locale {
    struct nvk_glibc_locale_data *locales[NVK_GLIBC_LOCALE_CATEGORIES];
    const unsigned short *ctype_b;
    const int *ctype_tolower;
    const int *ctype_toupper;
    const char *names[NVK_GLIBC_LOCALE_CATEGORIES];
};

_Static_assert(sizeof(void *) == 8,
               "the vendor locale bridge is only for x86_64 ELF");
_Static_assert(NVK_GLIBC_LC_ALL_INDEX < NVK_GLIBC_LOCALE_CATEGORIES,
               "glibc LC_ALL index is outside __locale_struct");
_Static_assert(NVK_GLIBC_LC_ALL_BIT == UINT32_C(0x40),
               "glibc x86_64 LC_ALL mask changed");
_Static_assert(NVK_GLIBC_CATEGORY_BITS == UINT32_C(0x1fbf),
               "glibc x86_64 category mask changed");
_Static_assert(offsetof(struct nvk_glibc_locale, ctype_b) == 13u * sizeof(void *),
               "glibc __ctype_b field offset changed");
_Static_assert(offsetof(struct nvk_glibc_locale, ctype_tolower) == 14u * sizeof(void *),
               "glibc __ctype_tolower field offset changed");
_Static_assert(offsetof(struct nvk_glibc_locale, ctype_toupper) == 15u * sizeof(void *),
               "glibc __ctype_toupper field offset changed");
_Static_assert(offsetof(struct nvk_glibc_locale, names) == 16u * sizeof(void *),
               "glibc __names field offset changed");
_Static_assert(sizeof(struct nvk_glibc_locale) == 29u * sizeof(void *),
               "glibc __locale_struct size changed");
_Static_assert(sizeof(int) == sizeof(int32_t),
               "glibc ctype map entries must be 32-bit int");

struct nvk_nvvm_locale_impl {
    struct nvk_glibc_locale glibc_c_locale;
    locale_t native_c_locale;
};

static _Atomic(struct nvk_nvvm_locale_impl *) g_active_locale;

struct nvk_thread_locale_state {
    struct nvk_nvvm_locale_impl *implementation;
    void *locale;
};

static _Thread_local struct nvk_thread_locale_state g_thread_locale;

static struct nvk_nvvm_locale_impl *active_locale(void)
{
    return atomic_load_explicit(&g_active_locale, memory_order_acquire);
}

static struct nvk_nvvm_locale_impl *context_implementation(void *context)
{
    const struct nvk_nvvm_locale_context *locale_context = context;
    if (!locale_context)
        return NULL;
    return locale_context->implementation;
}

static void *glibc_c_locale_handle(struct nvk_nvvm_locale_impl *implementation)
{
    return implementation ? (void *)&implementation->glibc_c_locale : NULL;
}

static bool valid_glibc_mask(int mask)
{
    if (mask < 0)
        return false;
    uint32_t bits = (uint32_t)mask;

    /* glibc accepts both LC_ALL_MASK and the historical 1 << LC_ALL form. */
    if (bits == NVK_GLIBC_LC_ALL_BIT)
        return true;
    return (bits & ~NVK_GLIBC_CATEGORY_BITS) == 0;
}

static bool valid_c_locale_name(const char *name)
{
    return name && (strcmp(name, "C") == 0 || strcmp(name, "POSIX") == 0);
}

static bool valid_base_locale(struct nvk_nvvm_locale_impl *implementation,
                              const void *base)
{
    return !base || base == (const void *)-1 ||
           base == glibc_c_locale_handle(implementation);
}

static void *nvk_glibc_newlocale(int category_mask,
                                 const char *locale_name,
                                 void *base)
{
    struct nvk_nvvm_locale_impl *implementation = active_locale();
    if (!implementation || !valid_glibc_mask(category_mask) ||
        !valid_c_locale_name(locale_name) ||
        !valid_base_locale(implementation, base)) {
        errno = EINVAL;
        return NULL;
    }
    return glibc_c_locale_handle(implementation);
}

static void *nvk_glibc_duplocale(void *locale)
{
    struct nvk_nvvm_locale_impl *implementation = active_locale();
    if (!implementation || !valid_base_locale(implementation, locale)) {
        errno = EINVAL;
        return NULL;
    }
    return glibc_c_locale_handle(implementation);
}

static void nvk_glibc_freelocale(void *locale)
{
    struct nvk_nvvm_locale_impl *implementation = active_locale();
    if (!implementation || !valid_base_locale(implementation, locale)) {
        errno = EINVAL;
        abort();
    }
    /* The supported C locale is context-owned and remains valid until destroy. */
}

static void *nvk_glibc_uselocale(void *locale)
{
    struct nvk_nvvm_locale_impl *implementation = active_locale();
    if (!implementation) {
        errno = EINVAL;
        return NULL;
    }

    const void *global_locale = (const void *)-1;
    if (g_thread_locale.implementation != implementation) {
        g_thread_locale.implementation = implementation;
        g_thread_locale.locale = (void *)global_locale;
    }

    void *previous = g_thread_locale.locale;
    if (!locale)
        return previous;
    if (locale != global_locale &&
        locale != glibc_c_locale_handle(implementation)) {
        errno = EINVAL;
        return NULL;
    }
    g_thread_locale.locale = locale;
    return previous;
}

static locale_t require_native_c_locale(const void *foreign_locale)
{
    struct nvk_nvvm_locale_impl *implementation = active_locale();
    if (!implementation ||
        (foreign_locale != glibc_c_locale_handle(implementation) &&
         foreign_locale != (const void *)-1)) {
        errno = EINVAL;
        abort();
    }
    return implementation->native_c_locale;
}

static char *nvk_glibc_nl_langinfo_l(int item, void *foreign_locale)
{
    locale_t locale = require_native_c_locale(foreign_locale);
    if (item != NVK_GLIBC_CODESET_ITEM) {
        errno = EINVAL;
        return (char *)"";
    }
    return nl_langinfo_l(CODESET, locale);
}

static size_t nvk_glibc_wcsftime_l(wchar_t *buffer, size_t maximum,
                                    const wchar_t *format,
                                    const struct tm *time_value,
                                    void *foreign_locale)
{
    locale_t locale = require_native_c_locale(foreign_locale);
    return wcsftime_l(buffer, maximum, format, time_value, locale);
}

static float nvk_glibc_strtof_l(const char *text, char **end, void *foreign_locale)
{
    locale_t locale = require_native_c_locale(foreign_locale);
    return strtof_l(text, end, locale);
}

static double nvk_glibc_strtod_l(const char *text, char **end,
                                  void *foreign_locale)
{
    locale_t locale = require_native_c_locale(foreign_locale);
    return strtod_l(text, end, locale);
}

static long double nvk_glibc_strtold_l(const char *text, char **end,
                                       void *foreign_locale)
{
    locale_t locale = require_native_c_locale(foreign_locale);
    return strtold_l(text, end, locale);
}

static int nvk_glibc_strcoll_l(const char *left, const char *right,
                               void *foreign_locale)
{
    locale_t locale = require_native_c_locale(foreign_locale);
    return strcoll_l(left, right, locale);
}

static size_t nvk_glibc_strxfrm_l(char *destination, const char *source,
                                  size_t size, void *foreign_locale)
{
    locale_t locale = require_native_c_locale(foreign_locale);
    return strxfrm_l(destination, source, size, locale);
}

static int nvk_glibc_wcscoll_l(const wchar_t *left, const wchar_t *right,
                               void *foreign_locale)
{
    locale_t locale = require_native_c_locale(foreign_locale);
    return wcscoll_l(left, right, locale);
}

static size_t nvk_glibc_wcsxfrm_l(wchar_t *destination,
                                  const wchar_t *source, size_t size,
                                  void *foreign_locale)
{
    locale_t locale = require_native_c_locale(foreign_locale);
    return wcsxfrm_l(destination, source, size, locale);
}

static wint_t nvk_glibc_towlower_l(wint_t character, void *foreign_locale)
{
    locale_t locale = require_native_c_locale(foreign_locale);
    return towlower_l(character, locale);
}

static wint_t nvk_glibc_towupper_l(wint_t character, void *foreign_locale)
{
    locale_t locale = require_native_c_locale(foreign_locale);
    return towupper_l(character, locale);
}

static wctype_t nvk_glibc_wctype_l(const char *property,
                                   void *foreign_locale)
{
    locale_t locale = require_native_c_locale(foreign_locale);
    return wctype_l(property, locale);
}

static int nvk_glibc_iswctype_l(wint_t character, wctype_t property,
                                void *foreign_locale)
{
    locale_t locale = require_native_c_locale(foreign_locale);
    return iswctype_l(character, property, locale);
}

static size_t nvk_glibc_strftime_l(char *buffer, size_t maximum,
                                   const char *format,
                                   const struct tm *time_value,
                                   void *foreign_locale)
{
    locale_t locale = require_native_c_locale(foreign_locale);
    return strftime_l(buffer, maximum, format, time_value, locale);
}

static void nvk_unsupported_l_import(void)
{
    errno = ENOTSUP;
    abort();
}

static size_t nvk_glibc_ctype_get_mb_cur_max(void)
{
    /* The worker locale is C/POSIX, whose multibyte maximum is one byte. */
    return 1;
}

static bool initialize_glibc_c_locale(struct nvk_glibc_locale *locale)
{
    typedef const unsigned short **(*ctype_b_loc_fn)(void);
    typedef const int32_t **(*ctype_map_loc_fn)(void);

    ctype_b_loc_fn get_ctype_b =
        (ctype_b_loc_fn)lnx_bind("__ctype_b_loc");
    ctype_map_loc_fn get_ctype_tolower =
        (ctype_map_loc_fn)lnx_bind("__ctype_tolower_loc");
    ctype_map_loc_fn get_ctype_toupper =
        (ctype_map_loc_fn)lnx_bind("__ctype_toupper_loc");
    if (!get_ctype_b || !get_ctype_tolower || !get_ctype_toupper)
        return false;

    const unsigned short **ctype_b = get_ctype_b();
    const int32_t **ctype_tolower = get_ctype_tolower();
    const int32_t **ctype_toupper = get_ctype_toupper();
    if (!ctype_b || !*ctype_b || !ctype_tolower || !*ctype_tolower ||
        !ctype_toupper || !*ctype_toupper)
        return false;

    memset(locale, 0, sizeof(*locale));
    locale->ctype_b = *ctype_b;
    locale->ctype_tolower = (const int *)*ctype_tolower;
    locale->ctype_toupper = (const int *)*ctype_toupper;
    for (size_t index = 0; index < NVK_GLIBC_LOCALE_CATEGORIES; ++index)
        locale->names[index] = "C";
    return true;
}

int nvk_nvvm_locale_init(struct nvk_nvvm_locale_context *context)
{
    if (!context) {
        errno = EINVAL;
        return -1;
    }
    if (context->implementation) {
        errno = EALREADY;
        return -1;
    }

    struct nvk_nvvm_locale_impl *implementation =
        calloc(1, sizeof(*implementation));
    if (!implementation)
        return -1;
    if (!initialize_glibc_c_locale(&implementation->glibc_c_locale)) {
        free(implementation);
        errno = ENOSYS;
        return -1;
    }

    implementation->native_c_locale =
        newlocale(LC_ALL_MASK, "C", (locale_t)0);
    if (!implementation->native_c_locale) {
        int saved_errno = errno;
        free(implementation);
        errno = saved_errno;
        return -1;
    }

    context->implementation = implementation;
    atomic_store_explicit(&g_active_locale, implementation,
                          memory_order_release);
    return 0;
}

void nvk_nvvm_locale_destroy(struct nvk_nvvm_locale_context *context)
{
    if (!context || !context->implementation)
        return;

    struct nvk_nvvm_locale_impl *implementation = context->implementation;
    struct nvk_nvvm_locale_impl *expected = implementation;
    (void)atomic_compare_exchange_strong_explicit(
        &g_active_locale, &expected, NULL, memory_order_acq_rel,
        memory_order_acquire);
    freelocale(implementation->native_c_locale);
    free(implementation);
    context->implementation = NULL;
}

void *nvk_nvvm_locale_resolve(void *context, const char *name)
{
    struct nvk_nvvm_locale_impl *implementation =
        context_implementation(context);
    if (!implementation || !name)
        return NULL;

    atomic_store_explicit(&g_active_locale, implementation,
                          memory_order_release);

#define NVK_NVVM_LOCALE_BIND(symbol, function) \
    if (strcmp(name, symbol) == 0) \
        return (void *)(function)
    NVK_NVVM_LOCALE_BIND("__newlocale", nvk_glibc_newlocale);
    NVK_NVVM_LOCALE_BIND("newlocale", nvk_glibc_newlocale);
    NVK_NVVM_LOCALE_BIND("__duplocale", nvk_glibc_duplocale);
    NVK_NVVM_LOCALE_BIND("duplocale", nvk_glibc_duplocale);
    NVK_NVVM_LOCALE_BIND("__freelocale", nvk_glibc_freelocale);
    NVK_NVVM_LOCALE_BIND("freelocale", nvk_glibc_freelocale);
    NVK_NVVM_LOCALE_BIND("__uselocale", nvk_glibc_uselocale);
    NVK_NVVM_LOCALE_BIND("uselocale", nvk_glibc_uselocale);

    NVK_NVVM_LOCALE_BIND("__nl_langinfo_l", nvk_glibc_nl_langinfo_l);
    NVK_NVVM_LOCALE_BIND("__wcsftime_l", nvk_glibc_wcsftime_l);
    NVK_NVVM_LOCALE_BIND("__strtof_l", nvk_glibc_strtof_l);
    NVK_NVVM_LOCALE_BIND("strtof_l", nvk_glibc_strtof_l);
    NVK_NVVM_LOCALE_BIND("__strtod_l", nvk_glibc_strtod_l);
    NVK_NVVM_LOCALE_BIND("strtod_l", nvk_glibc_strtod_l);
    NVK_NVVM_LOCALE_BIND("strtold_l", nvk_glibc_strtold_l);
    NVK_NVVM_LOCALE_BIND("__strcoll_l", nvk_glibc_strcoll_l);
    NVK_NVVM_LOCALE_BIND("strcoll_l", nvk_glibc_strcoll_l);
    NVK_NVVM_LOCALE_BIND("__strxfrm_l", nvk_glibc_strxfrm_l);
    NVK_NVVM_LOCALE_BIND("strxfrm_l", nvk_glibc_strxfrm_l);
    NVK_NVVM_LOCALE_BIND("__wcscoll_l", nvk_glibc_wcscoll_l);
    NVK_NVVM_LOCALE_BIND("wcscoll_l", nvk_glibc_wcscoll_l);
    NVK_NVVM_LOCALE_BIND("__wcsxfrm_l", nvk_glibc_wcsxfrm_l);
    NVK_NVVM_LOCALE_BIND("wcsxfrm_l", nvk_glibc_wcsxfrm_l);
    NVK_NVVM_LOCALE_BIND("__towlower_l", nvk_glibc_towlower_l);
    NVK_NVVM_LOCALE_BIND("towlower_l", nvk_glibc_towlower_l);
    NVK_NVVM_LOCALE_BIND("__towupper_l", nvk_glibc_towupper_l);
    NVK_NVVM_LOCALE_BIND("towupper_l", nvk_glibc_towupper_l);
    NVK_NVVM_LOCALE_BIND("__iswctype_l", nvk_glibc_iswctype_l);
    NVK_NVVM_LOCALE_BIND("iswctype_l", nvk_glibc_iswctype_l);
    NVK_NVVM_LOCALE_BIND("__wctype_l", nvk_glibc_wctype_l);
    NVK_NVVM_LOCALE_BIND("wctype_l", nvk_glibc_wctype_l);
    NVK_NVVM_LOCALE_BIND("__strftime_l", nvk_glibc_strftime_l);
    NVK_NVVM_LOCALE_BIND("strftime_l", nvk_glibc_strftime_l);

    NVK_NVVM_LOCALE_BIND("__ctype_get_mb_cur_max",
                         nvk_glibc_ctype_get_mb_cur_max);
    if (strcmp(name, "__ctype_b_loc") == 0 ||
        strcmp(name, "__ctype_tolower_loc") == 0 ||
        strcmp(name, "__ctype_toupper_loc") == 0)
        return lnx_bind(name);
#undef NVK_NVVM_LOCALE_BIND

    size_t name_length = strlen(name);
    if (name_length >= 2 && name[name_length - 2] == '_' &&
        name[name_length - 1] == 'l')
        return (void *)nvk_unsupported_l_import;

    return NULL;
}
