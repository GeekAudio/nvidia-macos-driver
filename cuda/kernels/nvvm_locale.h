#ifndef NVK_NVVM_LOCALE_H
#define NVK_NVVM_LOCALE_H

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque per-worker C/POSIX locale bridge for the isolated glibc ELF helper. */
struct nvk_nvvm_locale_context {
    void *implementation;
};

/*
 * Initialize a C-locale-only context. The context must be zero-initialized.
 * Returns 0 on success, -1 with errno set.
 */
int nvk_nvvm_locale_init(struct nvk_nvvm_locale_context *context);

/* Destroy a successfully initialized context after the ELF helper is idle. */
void nvk_nvvm_locale_destroy(struct nvk_nvvm_locale_context *context);

/* ELF import resolver callback; only supported locale imports are returned. */
void *nvk_nvvm_locale_resolve(void *context, const char *name);

#ifdef __cplusplus
}
#endif

#endif
