#ifndef R_GGML_LOG_H
#define R_GGML_LOG_H

#include <stdarg.h>
#include <stdio.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The queue lives only in ggmlR.so. Each copy of libggml.a binds this
 * immutable table once, on R's thread, before starting its workers. */
#define GGMLR_LOG_ABI 1u
typedef struct {
    unsigned int version;
    size_t size;
    void (*print)(int diagnostic, const char *format, va_list args);
    void (*flush)(void);
} ggmlR_log_api;
typedef const ggmlR_log_api *(*ggmlR_get_log_api_fn)(void);
const ggmlR_log_api *ggmlR_get_log_api_v1(void);
void r_ggml_bind_log(const ggmlR_log_api *api);
void r_ggml_flush_log(void);
int r_ggml_printf(const char *format, ...);
int r_ggml_fprintf(FILE *stream, const char *format, ...);
int r_ggml_vfprintf(FILE *stream, const char *format, va_list args);
int r_ggml_fputs(const char *s, FILE *stream);

#ifdef __cplusplus
}
#endif
#endif
