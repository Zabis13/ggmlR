/*
 * R-safe I/O implementation for ggml
 *
 * This file implements wrapper functions that redirect standard C I/O
 * to R's print functions. It includes R headers which is safe here
 * because this is a pure C file that doesn't use C++ standard library.
 */

/* We need to undef GGML_R_PACKAGE temporarily so we don't get the macro
 * redirections when including stdio.h for the FILE type definition */
#ifdef GGML_R_PACKAGE
#undef GGML_R_PACKAGE
#define WAS_GGML_R_PACKAGE
#endif

#include <stdio.h>
#include <stdarg.h>

#ifdef WAS_GGML_R_PACKAGE
#define GGML_R_PACKAGE
#undef WAS_GGML_R_PACKAGE
#endif

#include <R.h>
#include <Rinternals.h>
#include <R_ext/Print.h>
#include <stdatomic.h>
#include "r_ggml_log.h"

static _Atomic(const ggmlR_log_api *) log_api;

void r_ggml_bind_log(const ggmlR_log_api *api) {
    atomic_store(&log_api, api);
}

void r_ggml_flush_log(void) {
    const ggmlR_log_api *api = atomic_load(&log_api);
    if (api) api->flush();
}

static void log_message(int diagnostic, const char *format, va_list args) {
    const ggmlR_log_api *api = atomic_load(&log_api);
    if (api) api->print(diagnostic, format, args);
}

/* Non-NULL sentinels for stderr/stdout — the actual pointer value is never
 * dereferenced; our wrappers ignore the stream argument entirely. */
FILE * r_ggml_stderr_sentinel = (FILE *)1;
FILE * r_ggml_stdout_sentinel = (FILE *)1;

/*
 * fprintf replacement
 * Redirects all output to R's error stream (REprintf) for safety
 */
int r_ggml_fprintf(FILE *stream, const char *format, ...) {
    (void)stream;
    va_list args;
    va_start(args, format);
    log_message(1, format, args);
    va_end(args);
    return 0;
}

int r_ggml_vfprintf(FILE *stream, const char *format, va_list args) {
    (void)stream;
    log_message(1, format, args);
    return 0;
}

/*
 * printf replacement
 * Uses R's standard print function
 */
int r_ggml_printf(const char *format, ...) {
    va_list args;
    va_start(args, format);
    log_message(0, format, args);
    va_end(args);
    return 0;
}

int r_ggml_vprintf(const char *format, va_list args) {
    log_message(0, format, args);
    return 0;
}

/*
 * puts replacement
 */
int r_ggml_puts(const char *s) {
    r_ggml_printf("%s\n", s);
    return 0;
}

/*
 * putchar replacement
 */
int r_ggml_putchar(int c) {
    r_ggml_printf("%c", c);
    return c;
}

/*
 * fflush replacement - R handles flushing internally
 */
int r_ggml_fflush(FILE *stream) {
    (void)stream;
    return 0;
}

/*
 * fputs replacement
 */
int r_ggml_fputs(const char *s, FILE *stream) {
    (void)stream;
    r_ggml_fprintf(stream, "%s", s);
    return 0;
}

/* Called just before the abort path longjmps back to R, if anything has
 * registered.  Diagnostics that accumulate state during a run -- the ONNX node
 * ring, say -- have no other chance to print: Rf_error does not return, so
 * there is no code after the failure to print from, and R itself does not
 * exit, so atexit never fires.  A plain hook pointer keeps this file free of
 * any dependency on whatever registered it. */
void (*r_ggml_abort_hook)(void) = NULL;

/* Undoes state that C++ destructors would have undone, had Rf_error not
 * longjmp'd past them (see r_ggml_compat.h). Runs before r_ggml_abort_hook on
 * every path that leaves through Rf_error. */
void (*r_ggml_unwind_hook)(void) = NULL;

/*
 * abort replacement
 * Uses R's error() which performs a longjmp back to R
 */
void r_ggml_abort(const char *file, int line, const char *msg) {
    if (r_ggml_unwind_hook) r_ggml_unwind_hook();
    if (r_ggml_abort_hook) r_ggml_abort_hook();
    Rf_error("ggml fatal error at %s:%d: %s", file, line, msg);
    /* Rf_error never returns, but compiler needs this for noreturn attribute */
    while(1) {}
}

/*
 * _Exit/exit replacement
 */
void r_ggml_exit(int status) {
    if (r_ggml_unwind_hook) r_ggml_unwind_hook();
    Rf_error("ggml: exit called with status %d", status);
    /* Rf_error never returns */
    while(1) {}
}

/*
 * User-facing error — R-catchable via tryCatch(), unlike abort().
 */
void r_ggml_error(const char *format, ...) {
    va_list args;
    va_start(args, format);
    char buf[512];
    vsnprintf(buf, sizeof(buf), format, args);
    va_end(args);
    if (r_ggml_unwind_hook) r_ggml_unwind_hook();
    Rf_error("%s", buf);
    while(1) {}
}
