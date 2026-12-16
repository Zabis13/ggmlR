// Extended backend R interface
// Device management, registry, events, graph planning, buffer management

#include <R.h>
#include <Rinternals.h>
#include <string.h>
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "r_ptr_check.h"

// ============================================================================
// Device Type Constants
// ============================================================================

SEXP R_ggml_backend_device_type_cpu(void) {
    return ScalarInteger(GGML_BACKEND_DEVICE_TYPE_CPU);
}

SEXP R_ggml_backend_device_type_gpu(void) {
    return ScalarInteger(GGML_BACKEND_DEVICE_TYPE_GPU);
}

SEXP R_ggml_backend_device_type_igpu(void) {
    return ScalarInteger(GGML_BACKEND_DEVICE_TYPE_IGPU);
}

SEXP R_ggml_backend_device_type_accel(void) {
    return ScalarInteger(GGML_BACKEND_DEVICE_TYPE_ACCEL);
}

// ============================================================================
// Buffer Usage Constants
// ============================================================================

SEXP R_ggml_backend_buffer_usage_any(void) {
    return ScalarInteger(GGML_BACKEND_BUFFER_USAGE_ANY);
}

SEXP R_ggml_backend_buffer_usage_weights(void) {
    return ScalarInteger(GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
}

SEXP R_ggml_backend_buffer_usage_compute(void) {
    return ScalarInteger(GGML_BACKEND_BUFFER_USAGE_COMPUTE);
}

// Free the process-lifetime meta buffer-type cache. Called from .onUnload so
// valgrind doesn't report the cached buft contexts as leaked at exit.
SEXP R_ggml_backend_meta_free_cached_bufts(void) {
    ggml_backend_meta_free_cached_bufts();
    return R_NilValue;
}

// ============================================================================
// Device Enumeration
// ============================================================================

SEXP R_ggml_backend_dev_count(void) {
    size_t count = ggml_backend_dev_count();
    return ScalarReal((double)count);
}

SEXP R_ggml_backend_dev_get(SEXP index) {
    size_t idx = (size_t)asReal(index);
    ggml_backend_dev_t device = ggml_backend_dev_get(idx);

    if (device == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(device, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

SEXP R_ggml_backend_dev_by_name(SEXP name) {
    const char * dev_name = CHAR(STRING_ELT(name, 0));
    ggml_backend_dev_t device = ggml_backend_dev_by_name(dev_name);

    if (device == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(device, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

SEXP R_ggml_backend_dev_by_type(SEXP type) {
    enum ggml_backend_dev_type dev_type = (enum ggml_backend_dev_type)asInteger(type);
    ggml_backend_dev_t device = ggml_backend_dev_by_type(dev_type);

    if (device == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(device, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

// ============================================================================
// Device Properties
// ============================================================================

SEXP R_ggml_backend_dev_name(SEXP device_ptr) {
    ggml_backend_dev_t device = (ggml_backend_dev_t)R_ExternalPtrAddr(device_ptr);

    if (device == NULL) {
        error("Invalid device pointer");
    }

    const char * name = ggml_backend_dev_name(device);
    return mkString(name ? name : "");
}

SEXP R_ggml_backend_dev_description(SEXP device_ptr) {
    ggml_backend_dev_t device = (ggml_backend_dev_t)R_ExternalPtrAddr(device_ptr);

    if (device == NULL) {
        error("Invalid device pointer");
    }

    const char * desc = ggml_backend_dev_description(device);
    return mkString(desc ? desc : "");
}

SEXP R_ggml_backend_dev_memory(SEXP device_ptr) {
    ggml_backend_dev_t device = (ggml_backend_dev_t)R_ExternalPtrAddr(device_ptr);

    if (device == NULL) {
        error("Invalid device pointer");
    }

    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_memory(device, &free_mem, &total_mem);

    SEXP result = PROTECT(allocVector(REALSXP, 2));
    REAL(result)[0] = (double)free_mem;
    REAL(result)[1] = (double)total_mem;

    SEXP names = PROTECT(allocVector(STRSXP, 2));
    SET_STRING_ELT(names, 0, mkChar("free"));
    SET_STRING_ELT(names, 1, mkChar("total"));
    setAttrib(result, R_NamesSymbol, names);

    UNPROTECT(2);
    return result;
}

SEXP R_ggml_backend_dev_type(SEXP device_ptr) {
    ggml_backend_dev_t device = (ggml_backend_dev_t)R_ExternalPtrAddr(device_ptr);

    if (device == NULL) {
        error("Invalid device pointer");
    }

    enum ggml_backend_dev_type dev_type = ggml_backend_dev_type(device);
    return ScalarInteger((int)dev_type);
}

SEXP R_ggml_backend_dev_get_props(SEXP device_ptr) {
    ggml_backend_dev_t device = (ggml_backend_dev_t)R_ExternalPtrAddr(device_ptr);

    if (device == NULL) {
        error("Invalid device pointer");
    }

    struct ggml_backend_dev_props props;
    ggml_backend_dev_get_props(device, &props);

    // Return as a list
    SEXP result = PROTECT(allocVector(VECSXP, 7));
    SEXP names = PROTECT(allocVector(STRSXP, 7));

    SET_STRING_ELT(names, 0, mkChar("name"));
    SET_STRING_ELT(names, 1, mkChar("description"));
    SET_STRING_ELT(names, 2, mkChar("memory_free"));
    SET_STRING_ELT(names, 3, mkChar("memory_total"));
    SET_STRING_ELT(names, 4, mkChar("type"));
    SET_STRING_ELT(names, 5, mkChar("device_id"));
    SET_STRING_ELT(names, 6, mkChar("caps"));

    SET_VECTOR_ELT(result, 0, mkString(props.name ? props.name : ""));
    SET_VECTOR_ELT(result, 1, mkString(props.description ? props.description : ""));
    SET_VECTOR_ELT(result, 2, ScalarReal((double)props.memory_free));
    SET_VECTOR_ELT(result, 3, ScalarReal((double)props.memory_total));
    SET_VECTOR_ELT(result, 4, ScalarInteger((int)props.type));
    SET_VECTOR_ELT(result, 5, mkString(props.device_id ? props.device_id : ""));

    // Capabilities as a named logical vector
    SEXP caps = PROTECT(allocVector(LGLSXP, 4));
    SEXP caps_names = PROTECT(allocVector(STRSXP, 4));
    LOGICAL(caps)[0] = props.caps.async;
    LOGICAL(caps)[1] = props.caps.host_buffer;
    LOGICAL(caps)[2] = props.caps.buffer_from_host_ptr;
    LOGICAL(caps)[3] = props.caps.events;
    SET_STRING_ELT(caps_names, 0, mkChar("async"));
    SET_STRING_ELT(caps_names, 1, mkChar("host_buffer"));
    SET_STRING_ELT(caps_names, 2, mkChar("buffer_from_host_ptr"));
    SET_STRING_ELT(caps_names, 3, mkChar("events"));
    setAttrib(caps, R_NamesSymbol, caps_names);
    SET_VECTOR_ELT(result, 6, caps);

    setAttrib(result, R_NamesSymbol, names);
    UNPROTECT(4);
    return result;
}

// Default buffer type of a device. The buffer type is owned by the backend and
// lives as long as it does, so the returned pointer carries no finalizer and
// must not be freed by R.
SEXP R_ggml_backend_dev_buffer_type(SEXP device_ptr) {
    ggml_backend_dev_t device = (ggml_backend_dev_t) r_ptr_required(device_ptr, "device");

    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(device);
    if (buft == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(buft, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

// Pinned/host buffer type of a device, or NULL if the device has none (the CPU
// backend and several others legitimately return NULL here).
SEXP R_ggml_backend_dev_host_buffer_type(SEXP device_ptr) {
    ggml_backend_dev_t device = (ggml_backend_dev_t) r_ptr_required(device_ptr, "device");

    ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(device);
    if (buft == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(buft, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

SEXP R_ggml_backend_buft_name(SEXP buft_ptr) {
    ggml_backend_buffer_type_t buft =
        (ggml_backend_buffer_type_t) r_ptr_required(buft_ptr, "buffer type");

    const char * name = ggml_backend_buft_name(buft);
    return mkString(name ? name : "");
}

SEXP R_ggml_backend_buft_get_alignment(SEXP buft_ptr) {
    ggml_backend_buffer_type_t buft =
        (ggml_backend_buffer_type_t) r_ptr_required(buft_ptr, "buffer type");

    return ScalarReal((double) ggml_backend_buft_get_alignment(buft));
}

SEXP R_ggml_backend_buft_get_max_size(SEXP buft_ptr) {
    ggml_backend_buffer_type_t buft =
        (ggml_backend_buffer_type_t) r_ptr_required(buft_ptr, "buffer type");

    return ScalarReal((double) ggml_backend_buft_get_max_size(buft));
}

SEXP R_ggml_backend_buft_is_host(SEXP buft_ptr) {
    ggml_backend_buffer_type_t buft =
        (ggml_backend_buffer_type_t) r_ptr_required(buft_ptr, "buffer type");

    return ScalarLogical(ggml_backend_buft_is_host(buft));
}

SEXP R_ggml_backend_dev_supports_op(SEXP device_ptr, SEXP op_ptr) {
    ggml_backend_dev_t device = (ggml_backend_dev_t) r_ptr_required(device_ptr, "device");
    struct ggml_tensor * op = (struct ggml_tensor *) r_ptr_required(op_ptr, "tensor");

    bool supports = ggml_backend_dev_supports_op(device, op);
    return ScalarLogical(supports);
}

SEXP R_ggml_backend_dev_supports_buft(SEXP device_ptr, SEXP buft_ptr) {
    ggml_backend_dev_t device = (ggml_backend_dev_t) r_ptr_required(device_ptr, "device");
    ggml_backend_buffer_type_t buft =
        (ggml_backend_buffer_type_t) r_ptr_required(buft_ptr, "buffer type");

    bool supports = ggml_backend_dev_supports_buft(device, buft);
    return ScalarLogical(supports);
}

SEXP R_ggml_backend_dev_offload_op(SEXP device_ptr, SEXP op_ptr) {
    ggml_backend_dev_t device = (ggml_backend_dev_t) r_ptr_required(device_ptr, "device");
    struct ggml_tensor * op = (struct ggml_tensor *) r_ptr_required(op_ptr, "tensor");

    bool offload = ggml_backend_dev_offload_op(device, op);
    return ScalarLogical(offload);
}

SEXP R_ggml_backend_dev_init(SEXP device_ptr, SEXP params) {
    ggml_backend_dev_t device = (ggml_backend_dev_t)R_ExternalPtrAddr(device_ptr);

    if (device == NULL) {
        error("Invalid device pointer");
    }

    const char * params_str = NULL;
    if (params != R_NilValue && TYPEOF(params) == STRSXP) {
        params_str = CHAR(STRING_ELT(params, 0));
    }

    ggml_backend_t backend = ggml_backend_dev_init(device, params_str);

    if (backend == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(backend, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

// ============================================================================
// Backend Registry
// ============================================================================

SEXP R_ggml_backend_reg_count(void) {
    size_t count = ggml_backend_reg_count();
    return ScalarReal((double)count);
}

SEXP R_ggml_backend_reg_get(SEXP index) {
    size_t idx = (size_t)asReal(index);
    ggml_backend_reg_t reg = ggml_backend_reg_get(idx);

    if (reg == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(reg, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

SEXP R_ggml_backend_reg_by_name(SEXP name) {
    const char * reg_name = CHAR(STRING_ELT(name, 0));
    ggml_backend_reg_t reg = ggml_backend_reg_by_name(reg_name);

    if (reg == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(reg, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

SEXP R_ggml_backend_reg_name(SEXP reg_ptr) {
    ggml_backend_reg_t reg = (ggml_backend_reg_t)R_ExternalPtrAddr(reg_ptr);

    if (reg == NULL) {
        error("Invalid registry pointer");
    }

    const char * name = ggml_backend_reg_name(reg);
    return mkString(name ? name : "");
}

SEXP R_ggml_backend_reg_dev_count(SEXP reg_ptr) {
    ggml_backend_reg_t reg = (ggml_backend_reg_t)R_ExternalPtrAddr(reg_ptr);

    if (reg == NULL) {
        error("Invalid registry pointer");
    }

    size_t count = ggml_backend_reg_dev_count(reg);
    return ScalarReal((double)count);
}

SEXP R_ggml_backend_reg_dev_get(SEXP reg_ptr, SEXP index) {
    ggml_backend_reg_t reg = (ggml_backend_reg_t)R_ExternalPtrAddr(reg_ptr);

    if (reg == NULL) {
        error("Invalid registry pointer");
    }

    size_t idx = (size_t)asReal(index);
    ggml_backend_dev_t device = ggml_backend_reg_dev_get(reg, idx);

    if (device == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(device, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

SEXP R_ggml_backend_load(SEXP path) {
    const char * lib_path = CHAR(STRING_ELT(path, 0));
    ggml_backend_reg_t reg = ggml_backend_load(lib_path);

    if (reg == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(reg, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

SEXP R_ggml_backend_unload(SEXP reg_ptr) {
    ggml_backend_reg_t reg = (ggml_backend_reg_t) r_ptr_freeable(reg_ptr, "backend registry");

    if (reg != NULL) {
        ggml_backend_unload(reg);
    }

    return R_NilValue;
}

SEXP R_ggml_backend_load_all(void) {
    ggml_backend_load_all();
    return R_NilValue;
}

// ============================================================================
// Events
// ============================================================================

SEXP R_ggml_backend_event_new(SEXP device_ptr) {
    ggml_backend_dev_t device = (ggml_backend_dev_t)R_ExternalPtrAddr(device_ptr);

    if (device == NULL) {
        error("Invalid device pointer");
    }

    ggml_backend_event_t event = ggml_backend_event_new(device);

    if (event == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(event, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

SEXP R_ggml_backend_event_free(SEXP event_ptr) {
    ggml_backend_event_t event = (ggml_backend_event_t) r_ptr_freeable(event_ptr, "event");

    if (event != NULL) {
        ggml_backend_event_free(event);
        R_ClearExternalPtr(event_ptr);
    }

    return R_NilValue;
}

SEXP R_ggml_backend_event_record(SEXP event_ptr, SEXP backend_ptr) {
    ggml_backend_event_t event = (ggml_backend_event_t)R_ExternalPtrAddr(event_ptr);
    ggml_backend_t backend = (ggml_backend_t)R_ExternalPtrAddr(backend_ptr);

    if (event == NULL) {
        error("Invalid event pointer");
    }
    if (backend == NULL) {
        error("Invalid backend pointer");
    }

    ggml_backend_event_record(event, backend);
    return R_NilValue;
}

SEXP R_ggml_backend_event_synchronize(SEXP event_ptr) {
    ggml_backend_event_t event = (ggml_backend_event_t)R_ExternalPtrAddr(event_ptr);

    if (event == NULL) {
        error("Invalid event pointer");
    }

    ggml_backend_event_synchronize(event);
    return R_NilValue;
}

SEXP R_ggml_backend_event_wait(SEXP backend_ptr, SEXP event_ptr) {
    ggml_backend_t backend = (ggml_backend_t)R_ExternalPtrAddr(backend_ptr);
    ggml_backend_event_t event = (ggml_backend_event_t)R_ExternalPtrAddr(event_ptr);

    if (backend == NULL) {
        error("Invalid backend pointer");
    }
    if (event == NULL) {
        error("Invalid event pointer");
    }

    ggml_backend_event_wait(backend, event);
    return R_NilValue;
}

// ============================================================================
// Graph Planning
// ============================================================================

SEXP R_ggml_backend_graph_plan_create(SEXP backend_ptr, SEXP graph_ptr) {
    ggml_backend_t backend = (ggml_backend_t)R_ExternalPtrAddr(backend_ptr);
    struct ggml_cgraph * graph = (struct ggml_cgraph *)R_ExternalPtrAddr(graph_ptr);

    if (backend == NULL) {
        error("Invalid backend pointer");
    }
    if (graph == NULL) {
        error("Invalid graph pointer");
    }

    ggml_backend_graph_plan_t plan = ggml_backend_graph_plan_create(backend, graph);

    if (plan == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(plan, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

SEXP R_ggml_backend_graph_plan_free(SEXP backend_ptr, SEXP plan_ptr) {
    ggml_backend_t backend = (ggml_backend_t) r_ptr_required(backend_ptr, "backend");
    ggml_backend_graph_plan_t plan =
        (ggml_backend_graph_plan_t) r_ptr_freeable(plan_ptr, "graph plan");

    if (plan != NULL) {
        ggml_backend_graph_plan_free(backend, plan);
        R_ClearExternalPtr(plan_ptr);
    }

    return R_NilValue;
}

SEXP R_ggml_backend_graph_plan_compute(SEXP backend_ptr, SEXP plan_ptr) {
    ggml_backend_t backend = (ggml_backend_t)R_ExternalPtrAddr(backend_ptr);
    ggml_backend_graph_plan_t plan = (ggml_backend_graph_plan_t)R_ExternalPtrAddr(plan_ptr);

    if (backend == NULL) {
        error("Invalid backend pointer");
    }
    if (plan == NULL) {
        error("Invalid plan pointer");
    }

    enum ggml_status status = ggml_backend_graph_plan_compute(backend, plan);
    return ScalarInteger((int)status);
}

// ============================================================================
// Async Tensor Operations
// ============================================================================

SEXP R_ggml_backend_tensor_set_async(SEXP backend_ptr, SEXP tensor_ptr, SEXP data, SEXP offset, SEXP size) {
    ggml_backend_t backend = (ggml_backend_t)R_ExternalPtrAddr(backend_ptr);
    struct ggml_tensor * tensor = (struct ggml_tensor *)R_ExternalPtrAddr(tensor_ptr);

    if (backend == NULL) {
        error("Invalid backend pointer");
    }
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    size_t off = (size_t)asReal(offset);
    size_t sz = (size_t)asReal(size);

    // Convert R data to appropriate format
    void * data_ptr = NULL;
    if (TYPEOF(data) == REALSXP) {
        data_ptr = REAL(data);
    } else if (TYPEOF(data) == INTSXP) {
        data_ptr = INTEGER(data);
    } else {
        error("Data must be numeric or integer vector");
    }

    ggml_backend_tensor_set_async(backend, tensor, data_ptr, off, sz);
    return R_NilValue;
}

SEXP R_ggml_backend_tensor_get_async(SEXP backend_ptr, SEXP tensor_ptr, SEXP offset, SEXP size) {
    ggml_backend_t backend = (ggml_backend_t)R_ExternalPtrAddr(backend_ptr);
    struct ggml_tensor * tensor = (struct ggml_tensor *)R_ExternalPtrAddr(tensor_ptr);

    if (backend == NULL) {
        error("Invalid backend pointer");
    }
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    size_t off = (size_t)asReal(offset);
    size_t sz = (size_t)asReal(size);

    // Raw bytes land in a double vector: ceil(sz/8) elements hold all sz bytes.
    // (Was sz/sizeof(float) doubles: twice the length, the second half never
    // written, and for sz < 4 a zero-length vector that the copy overran.)
    // The tail past sz is zeroed so no uninitialised bytes reach R.
    size_t n_doubles = (sz + sizeof(double) - 1) / sizeof(double);
    SEXP result = PROTECT(allocVector(REALSXP, (R_xlen_t)n_doubles));
    if (n_doubles > 0) {
        memset(REAL(result), 0, n_doubles * sizeof(double));
        ggml_backend_tensor_get_async(backend, tensor, REAL(result), off, sz);
    }

    UNPROTECT(1);
    return result;
}

SEXP R_ggml_backend_tensor_copy_async(SEXP backend_src_ptr, SEXP backend_dst_ptr, SEXP src_ptr, SEXP dst_ptr) {
    ggml_backend_t backend_src = (ggml_backend_t)R_ExternalPtrAddr(backend_src_ptr);
    ggml_backend_t backend_dst = (ggml_backend_t)R_ExternalPtrAddr(backend_dst_ptr);
    struct ggml_tensor * src = (struct ggml_tensor *)R_ExternalPtrAddr(src_ptr);
    struct ggml_tensor * dst = (struct ggml_tensor *)R_ExternalPtrAddr(dst_ptr);

    if (backend_src == NULL || backend_dst == NULL) {
        error("Invalid backend pointer");
    }
    if (src == NULL || dst == NULL) {
        error("Invalid tensor pointer");
    }

    ggml_backend_tensor_copy_async(backend_src, backend_dst, src, dst);
    return R_NilValue;
}

// ag_buffer_copy_from(): copy a device tensor of k columns (2-d [rows, k], or
// N-d with the leading axes making up a column) into columns
// col_offset..col_offset+k-1 of a buffer tensor [rows, capacity], device to
// device. Every precondition is an R error here: ggml_backend_tensor_copy*()
// GGML_ASSERTs on a layout mismatch, which would take the R session down.
// A tensor in host memory or on another device is not copied: the call returns
// the reason as a string (NULL after a copy), and the R side decides -- an
// error, or the host path when via_host = "allow".
//
// Two backends on one Vulkan device: cpy_tensor_async declines (see the
// DIVERGENCE note there), so ggml synchronizes both and does a blocking
// buffer-to-buffer copy. One backend: the copy is queued, hence the final
// synchronize -- the write is synchronous either way, like ag_buffer_write().
SEXP R_ag_buffer_copy_cols(SEXP backend_src_ptr, SEXP backend_dst_ptr,
                           SEXP src_ptr, SEXP dst_ptr, SEXP col_offset_sexp) {
    ggml_backend_t backend_src = (ggml_backend_t) r_ptr_required(backend_src_ptr, "source backend");
    ggml_backend_t backend_dst = (ggml_backend_t) r_ptr_required(backend_dst_ptr, "buffer backend");
    struct ggml_tensor * src = (struct ggml_tensor *) r_ptr_required(src_ptr, "source tensor");
    struct ggml_tensor * dst = (struct ggml_tensor *) r_ptr_required(dst_ptr, "buffer tensor");
    const double off_d = asReal(col_offset_sexp);

    if (src->type != GGML_TYPE_F32) {
        error("ag_buffer_copy_from: tensor must be f32, got %s", ggml_type_name(src->type));
    }
    if (!ggml_is_contiguous(src)) {
        error("ag_buffer_copy_from: tensor must be contiguous");
    }
    // N-d: the leading axes of the tensor make up one column of the buffer and
    // the rest count the columns, so the buffer's row count must be the
    // product of the first d axes for some d (ne0, ne0*ne1, ...).
    int64_t lead = 1, k = 0;
    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        lead *= src->ne[d];
        if (lead == dst->ne[0]) {
            k = 1;
            for (int j = d + 1; j < GGML_MAX_DIMS; j++) k *= src->ne[j];
            break;
        }
        if (lead > dst->ne[0]) break;
    }
    if (lead != dst->ne[0]) {
        error("ag_buffer_copy_from: tensor [%lld, %lld, %lld, %lld] does not split into "
              "columns of the buffer's %lld rows (the rows must be the product of its "
              "leading axes)",
              (long long) src->ne[0], (long long) src->ne[1], (long long) src->ne[2],
              (long long) src->ne[3], (long long) dst->ne[0]);
    }
    if (ISNAN(off_d) || off_d < 0 || off_d != (double)(int64_t) off_d ||
        off_d + (double) k > (double) dst->ne[1]) {
        error("ag_buffer_copy_from: columns %.0f..%.0f are outside the buffer (capacity %lld)",
              off_d, off_d + (double) k - 1, (long long) dst->ne[1]);
    }
    if (src->buffer == NULL || src->data == NULL) {
        error("ag_buffer_copy_from: tensor has no backend memory");
    }
    if (dst->buffer == NULL || dst->data == NULL) {
        error("ag_buffer_copy_from: buffer has no device memory");
    }
    // A copy that would have to go through the host is not made here: the
    // reason is returned and the R side errors or falls back (via_host).
    if (ggml_backend_buffer_is_host(src->buffer)) {
        return mkString("the tensor is in host memory");
    }
    ggml_backend_dev_t dev_src = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(src->buffer));
    ggml_backend_dev_t dev_dst = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(dst->buffer));
    if (dev_src == NULL || dev_src != dev_dst) {
        char msg[512];
        snprintf(msg, sizeof msg, "the tensor is on device '%s', the buffer on '%s'",
                 dev_src ? ggml_backend_dev_name(dev_src) : "?",
                 dev_dst ? ggml_backend_dev_name(dev_dst) : "?");
        return mkString(msg);
    }
    if (ggml_backend_get_device(backend_src) != dev_src) {
        error("ag_buffer_copy_from: backend is not the one the tensor's memory belongs to");
    }
    if (k == 0) {
        return R_NilValue;
    }

    // A view of the target columns, bound to the buffer's memory, in src's
    // own shape (the copy wants equal layouts). Columns are contiguous in
    // ne1 and src is contiguous, so the bytes line up.
    struct ggml_init_params ip = { ggml_tensor_overhead() + 256, NULL, true };
    struct ggml_context * ctx = ggml_init(ip);
    if (ctx == NULL) {
        error("ag_buffer_copy_from: could not create a context for the view");
    }
    const size_t offset = (size_t) off_d * dst->nb[1];
    struct ggml_tensor * view = ggml_view_4d(ctx, dst, src->ne[0], src->ne[1], src->ne[2],
                                             src->ne[3], src->nb[1], src->nb[2], src->nb[3],
                                             offset);
    if (ggml_backend_view_init(view) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        error("ag_buffer_copy_from: failed to bind the view to the buffer");
    }
    ggml_backend_tensor_copy_async(backend_src, backend_dst, src, view);
    ggml_backend_synchronize(backend_dst);
    ggml_free(ctx);
    return R_NilValue;
}

// ============================================================================
// Buffer Management
// ============================================================================

SEXP R_ggml_backend_buffer_clear(SEXP buffer_ptr, SEXP value) {
    ggml_backend_buffer_t buffer = (ggml_backend_buffer_t)R_ExternalPtrAddr(buffer_ptr);

    if (buffer == NULL) {
        error("Invalid buffer pointer");
    }

    uint8_t val = (uint8_t)asInteger(value);
    ggml_backend_buffer_clear(buffer, val);
    return R_NilValue;
}

SEXP R_ggml_backend_buffer_set_usage(SEXP buffer_ptr, SEXP usage) {
    ggml_backend_buffer_t buffer = (ggml_backend_buffer_t)R_ExternalPtrAddr(buffer_ptr);

    if (buffer == NULL) {
        error("Invalid buffer pointer");
    }

    enum ggml_backend_buffer_usage buf_usage = (enum ggml_backend_buffer_usage)asInteger(usage);
    ggml_backend_buffer_set_usage(buffer, buf_usage);
    return R_NilValue;
}

SEXP R_ggml_backend_buffer_get_usage(SEXP buffer_ptr) {
    ggml_backend_buffer_t buffer = (ggml_backend_buffer_t)R_ExternalPtrAddr(buffer_ptr);

    if (buffer == NULL) {
        error("Invalid buffer pointer");
    }

    enum ggml_backend_buffer_usage usage = ggml_backend_buffer_get_usage(buffer);
    return ScalarInteger((int)usage);
}

SEXP R_ggml_backend_buffer_reset(SEXP buffer_ptr) {
    ggml_backend_buffer_t buffer = (ggml_backend_buffer_t)R_ExternalPtrAddr(buffer_ptr);

    if (buffer == NULL) {
        error("Invalid buffer pointer");
    }

    ggml_backend_buffer_reset(buffer);
    return R_NilValue;
}

SEXP R_ggml_backend_buffer_is_host(SEXP buffer_ptr) {
    ggml_backend_buffer_t buffer = (ggml_backend_buffer_t)R_ExternalPtrAddr(buffer_ptr);

    if (buffer == NULL) {
        error("Invalid buffer pointer");
    }

    bool is_host = ggml_backend_buffer_is_host(buffer);
    return ScalarLogical(is_host);
}

// ============================================================================
// Direct Backend Initialization
// ============================================================================

SEXP R_ggml_backend_init_by_name(SEXP name, SEXP params) {
    const char * backend_name = CHAR(STRING_ELT(name, 0));
    const char * params_str = NULL;

    if (params != R_NilValue && TYPEOF(params) == STRSXP) {
        params_str = CHAR(STRING_ELT(params, 0));
    }

    ggml_backend_t backend = ggml_backend_init_by_name(backend_name, params_str);

    if (backend == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(backend, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

SEXP R_ggml_backend_init_by_type(SEXP type, SEXP params) {
    enum ggml_backend_dev_type dev_type = (enum ggml_backend_dev_type)asInteger(type);
    const char * params_str = NULL;

    if (params != R_NilValue && TYPEOF(params) == STRSXP) {
        params_str = CHAR(STRING_ELT(params, 0));
    }

    ggml_backend_t backend = ggml_backend_init_by_type(dev_type, params_str);

    if (backend == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(backend, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

SEXP R_ggml_backend_init_best(void) {
    ggml_backend_t backend = ggml_backend_init_best();

    if (backend == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(backend, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

SEXP R_ggml_backend_synchronize(SEXP backend_ptr) {
    ggml_backend_t backend = (ggml_backend_t)R_ExternalPtrAddr(backend_ptr);

    if (backend == NULL) {
        error("Invalid backend pointer");
    }

    ggml_backend_synchronize(backend);
    return R_NilValue;
}

SEXP R_ggml_backend_get_device(SEXP backend_ptr) {
    ggml_backend_t backend = (ggml_backend_t)R_ExternalPtrAddr(backend_ptr);

    if (backend == NULL) {
        error("Invalid backend pointer");
    }

    ggml_backend_dev_t device = ggml_backend_get_device(backend);

    if (device == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(device, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

// ============================================================================
// Async Graph Compute
// ============================================================================

SEXP R_ggml_backend_graph_compute_async(SEXP backend_ptr, SEXP graph_ptr) {
    ggml_backend_t backend = (ggml_backend_t) r_ptr_required(backend_ptr, "backend");
    struct ggml_cgraph * graph = (struct ggml_cgraph *) r_ptr_required(graph_ptr, "graph");

    enum ggml_status status = ggml_backend_graph_compute_async(backend, graph);
    return ScalarInteger((int)status);
}

// ============================================================================
// Multi-buffer Operations
// ============================================================================

static void r_ggml_multi_buffer_finalizer(SEXP ptr) {
    ggml_backend_buffer_t buffer = (ggml_backend_buffer_t) R_ExternalPtrAddr(ptr);
    if (buffer != NULL) {
        ggml_backend_buffer_free(buffer);
        R_ClearExternalPtr(ptr);
    }
}

SEXP R_ggml_backend_multi_buffer_alloc_buffer(SEXP buffers_list) {
    if (TYPEOF(buffers_list) != VECSXP) {
        error("buffers must be a list of buffer pointers");
    }

    size_t n_buffers = (size_t)LENGTH(buffers_list);
    if (n_buffers == 0) {
        error("buffers list cannot be empty");
    }

    ggml_backend_buffer_t * buffers = (ggml_backend_buffer_t *)R_alloc(n_buffers, sizeof(ggml_backend_buffer_t));

    for (size_t i = 0; i < n_buffers; i++) {
        SEXP buf_ptr = VECTOR_ELT(buffers_list, i);
        if (TYPEOF(buf_ptr) != EXTPTRSXP) {
            error("buffers[[%zu]] is not an external pointer", i + 1);
        }
        buffers[i] = (ggml_backend_buffer_t)R_ExternalPtrAddr(buf_ptr);
        if (buffers[i] == NULL) {
            error("Invalid buffer pointer at index %zu", i);
        }
    }

    ggml_backend_buffer_t multi_buffer = ggml_backend_multi_buffer_alloc_buffer(buffers, n_buffers);

    if (multi_buffer == NULL) {
        error("Failed to allocate multi-buffer");
    }

    // The multi-buffer takes ownership of the source buffers and frees them in
    // its own free_buffer. Clear the source external pointers so their R
    // finalizers become no-ops (otherwise GC would double-free the buffers).
    for (size_t i = 0; i < n_buffers; i++) {
        R_ClearExternalPtr(VECTOR_ELT(buffers_list, i));
    }

    // Keep the source list reachable via the tag: its elements' tags hold the
    // backends, which the GPU buffer_free may dereference when the multi-buffer
    // is finalized.
    SEXP ptr = PROTECT(R_MakeExternalPtr(multi_buffer, buffers_list, R_NilValue));
    R_RegisterCFinalizerEx(ptr, r_ggml_multi_buffer_finalizer, TRUE);
    UNPROTECT(1);
    return ptr;
}

SEXP R_ggml_backend_buffer_is_multi_buffer(SEXP buffer_ptr) {
    ggml_backend_buffer_t buffer = (ggml_backend_buffer_t)R_ExternalPtrAddr(buffer_ptr);

    if (buffer == NULL) {
        error("Invalid buffer pointer");
    }

    return ScalarLogical(ggml_backend_buffer_is_multi_buffer(buffer));
}

SEXP R_ggml_backend_multi_buffer_set_usage(SEXP buffer_ptr, SEXP usage) {
    ggml_backend_buffer_t buffer = (ggml_backend_buffer_t)R_ExternalPtrAddr(buffer_ptr);

    if (buffer == NULL) {
        error("Invalid buffer pointer");
    }

    enum ggml_backend_buffer_usage buf_usage = (enum ggml_backend_buffer_usage)asInteger(usage);
    ggml_backend_multi_buffer_set_usage(buffer, buf_usage);
    return R_NilValue;
}

// ============================================================================
// Backend Registration
// ============================================================================

SEXP R_ggml_backend_register(SEXP reg_ptr) {
    ggml_backend_reg_t reg = (ggml_backend_reg_t)R_ExternalPtrAddr(reg_ptr);

    if (reg == NULL) {
        error("Invalid registry pointer");
    }

    ggml_backend_register(reg);
    return R_NilValue;
}

SEXP R_ggml_backend_device_register(SEXP device_ptr) {
    ggml_backend_dev_t device = (ggml_backend_dev_t) r_ptr_required(device_ptr, "device");

    ggml_backend_device_register(device);
    return R_NilValue;
}

// ============================================================================
// Meta backend (tensor parallelism across multiple devices)
// ============================================================================

// User data carried alongside the C callback. Holds the R closure that
// computes the split state plus a flag for sticky errors so we don't keep
// re-entering R after a failure.
typedef struct {
    SEXP fn;            // R function: function(tensor_info, n_devs) -> list(axis, ne, n_segments)
    SEXP env;           // evaluation environment
    size_t n_devs;
    int    error_flag;  // becomes 1 if any callback invocation reported an R error
} r_meta_callback_ud_t;

// Builds a small R-side description of the tensor for the user's callback.
// Keeps everything inside one PROTECT level to keep the trampoline lean.
static SEXP r_meta_make_tensor_info(const struct ggml_tensor * t) {
    SEXP info = PROTECT(Rf_allocVector(VECSXP, 5));
    SEXP names = PROTECT(Rf_allocVector(STRSXP, 5));

    SET_STRING_ELT(names, 0, Rf_mkChar("name"));
    SET_STRING_ELT(names, 1, Rf_mkChar("type"));
    SET_STRING_ELT(names, 2, Rf_mkChar("ne"));
    SET_STRING_ELT(names, 3, Rf_mkChar("op"));
    SET_STRING_ELT(names, 4, Rf_mkChar("flags"));

    SET_VECTOR_ELT(info, 0, Rf_mkString(t->name));
    SET_VECTOR_ELT(info, 1, Rf_ScalarInteger((int) t->type));

    SEXP ne = PROTECT(Rf_allocVector(REALSXP, GGML_MAX_DIMS));
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        REAL(ne)[i] = (double) t->ne[i];
    }
    SET_VECTOR_ELT(info, 2, ne);
    UNPROTECT(1);

    SET_VECTOR_ELT(info, 3, Rf_ScalarInteger((int) t->op));
    SET_VECTOR_ELT(info, 4, Rf_ScalarInteger((int) t->flags));

    Rf_setAttrib(info, R_NamesSymbol, names);
    UNPROTECT(2);
    return info;
}

// Default (safe) split state returned when the R callback fails or returns
// something unparseable: MIRRORED, n_segments = 1, ne is the original shape
// repeated for every device.
static struct ggml_backend_meta_split_state r_meta_default_split_state(const struct ggml_tensor * t, size_t n_devs) {
    // Fields are set by name, not positionally: ggml 0.27 inserted nr[16]
    // (per-segment repeat count) between ne[] and n_segments, which shifted a
    // positional initializer's n_segments into nr[0]. ggml multiplies every
    // ne by nr[s], so each segment must repeat at least once.
    struct ggml_backend_meta_split_state ret;
    memset(&ret, 0, sizeof(ret));
    ret.axis       = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    ret.n_segments = 1;
    for (size_t s = 0; s < sizeof(ret.nr) / sizeof(ret.nr[0]); s++) {
        ret.nr[s] = 1;
    }
    for (size_t d = 0; d < n_devs && d < (size_t) GGML_BACKEND_META_MAX_DEVICES; d++) {
        // For MIRRORED the per-device ne is just the tensor's own ne[axis],
        // but axis is meaningless for mirrored; ggml only inspects axis here.
        ret.ne[d] = 0;
    }
    return ret;
}

// C trampoline registered with ggml. Must be safe to call from any context
// reachable through the meta backend; in practice ggml-0.11.0 invokes this
// only from the thread that drives the API.
static struct ggml_backend_meta_split_state r_meta_split_state_trampoline(const struct ggml_tensor * tensor, void * userdata) {
    r_meta_callback_ud_t * ud = (r_meta_callback_ud_t *) userdata;

    // Sticky error: if we already failed once, stop calling into R and return
    // a safe default for every subsequent tensor — otherwise a broken callback
    // would spray errors for every tensor in the model.
    if (ud == NULL || ud->error_flag) {
        return r_meta_default_split_state(tensor, ud ? ud->n_devs : 1);
    }

    SEXP tensor_info = PROTECT(r_meta_make_tensor_info(tensor));
    SEXP n_devs_sxp  = PROTECT(Rf_ScalarInteger((int) ud->n_devs));
    SEXP call        = PROTECT(Rf_lang3(ud->fn, tensor_info, n_devs_sxp));

    int err = 0;
    SEXP result = R_tryEvalSilent(call, ud->env, &err);

    struct ggml_backend_meta_split_state ret = r_meta_default_split_state(tensor, ud->n_devs);

    if (err) {
        ud->error_flag = 1;
        UNPROTECT(3);
        return ret;
    }

    // The R wrapper (ggml_backend_meta_device) catches user errors with
    // tryCatch and returns a sentinel object of class "ggmlR_meta_split_error"
    // instead of letting the error propagate (which a session-level
    // options(error = recover/browser) would otherwise hijack). Treat the
    // sentinel exactly like a raw R error: sticky fallback to MIRRORED.
    if (result != R_NilValue && Rf_inherits(result, "ggmlR_meta_split_error")) {
        ud->error_flag = 1;
        UNPROTECT(3);
        return ret;
    }

    if (result != R_NilValue && Rf_isVectorList(result)) {
        PROTECT(result);
        SEXP axis_sxp       = R_NilValue;
        SEXP ne_sxp         = R_NilValue;
        SEXP n_segments_sxp = R_NilValue;
        SEXP names          = Rf_getAttrib(result, R_NamesSymbol);
        if (names != R_NilValue) {
            for (R_xlen_t i = 0; i < XLENGTH(result); i++) {
                const char * nm = CHAR(STRING_ELT(names, i));
                SEXP v = VECTOR_ELT(result, i);
                if      (strcmp(nm, "axis")       == 0) axis_sxp       = v;
                else if (strcmp(nm, "ne")         == 0) ne_sxp         = v;
                else if (strcmp(nm, "n_segments") == 0) n_segments_sxp = v;
            }
        }

        if (axis_sxp != R_NilValue && (Rf_isInteger(axis_sxp) || Rf_isReal(axis_sxp))) {
            ret.axis = (enum ggml_backend_meta_split_axis) Rf_asInteger(axis_sxp);
        }
        if (n_segments_sxp != R_NilValue && (Rf_isInteger(n_segments_sxp) || Rf_isReal(n_segments_sxp))) {
            int ns = Rf_asInteger(n_segments_sxp);
            // nr[] has one slot per segment, so more segments than that would
            // be read past its end.
            const int ns_max = (int) (sizeof(ret.nr) / sizeof(ret.nr[0]));
            if (ns >= 1 && ns <= ns_max) {
                ret.n_segments = (uint32_t) ns;
            }
        }
        if (ne_sxp != R_NilValue && (Rf_isInteger(ne_sxp) || Rf_isReal(ne_sxp))) {
            const R_xlen_t want = (R_xlen_t) ret.n_segments * (R_xlen_t) ud->n_devs;
            const R_xlen_t have = XLENGTH(ne_sxp);
            const R_xlen_t cap  = (R_xlen_t) (16 * GGML_BACKEND_META_MAX_DEVICES);
            const R_xlen_t lim  = want < have ? want : have;
            const R_xlen_t use  = lim  < cap  ? lim  : cap;
            if (Rf_isInteger(ne_sxp)) {
                for (R_xlen_t i = 0; i < use; i++) {
                    ret.ne[i] = (int64_t) INTEGER(ne_sxp)[i];
                }
            } else {
                for (R_xlen_t i = 0; i < use; i++) {
                    ret.ne[i] = (int64_t) REAL(ne_sxp)[i];
                }
            }
        }
        UNPROTECT(1);
    }

    UNPROTECT(3);
    return ret;
}

// Finalizer for the meta-device XPtr: releases the preserved R objects.
// Note: ggml does not currently expose a destroy callback for meta devices,
// so the device itself outlives the finalizer; this is acceptable because the
// finalizer only fires when no R-side reference remains, which implies the
// device is no longer reachable from R code either.
static void r_meta_callback_ud_finalizer(SEXP xp) {
    r_meta_callback_ud_t * ud = (r_meta_callback_ud_t *) R_ExternalPtrAddr(xp);
    if (ud != NULL) {
        if (ud->fn  != R_NilValue) R_ReleaseObject(ud->fn);
        if (ud->env != R_NilValue) R_ReleaseObject(ud->env);
        free(ud);
        R_ClearExternalPtr(xp);
    }
}

SEXP R_ggml_backend_meta_device(SEXP devs_list, SEXP fn, SEXP env) {
    if (TYPEOF(devs_list) != VECSXP) {
        Rf_error("devs must be a list of device external pointers");
    }
    const R_xlen_t n_devs = XLENGTH(devs_list);
    if (n_devs <= 0 || n_devs > GGML_BACKEND_META_MAX_DEVICES) {
        Rf_error("n_devs must be in [1, %d]", GGML_BACKEND_META_MAX_DEVICES);
    }
    if (!Rf_isFunction(fn)) {
        Rf_error("fn must be a function(tensor_info, n_devs)");
    }
    if (!Rf_isEnvironment(env)) {
        Rf_error("env must be an environment");
    }

    ggml_backend_dev_t devs[GGML_BACKEND_META_MAX_DEVICES];
    for (R_xlen_t i = 0; i < n_devs; i++) {
        SEXP p = VECTOR_ELT(devs_list, i);
        if (TYPEOF(p) != EXTPTRSXP) {
            Rf_error("devs[[%d]] is not an external pointer", (int)(i+1));
        }
        ggml_backend_dev_t d = (ggml_backend_dev_t) R_ExternalPtrAddr(p);
        if (d == NULL) {
            Rf_error("devs[[%d]] is a NULL device pointer", (int)(i+1));
        }
        devs[i] = d;
    }

    r_meta_callback_ud_t * ud = (r_meta_callback_ud_t *) calloc(1, sizeof(r_meta_callback_ud_t));
    if (ud == NULL) {
        Rf_error("out of memory");
    }
    ud->fn         = fn;
    ud->env        = env;
    ud->n_devs     = (size_t) n_devs;
    ud->error_flag = 0;
    R_PreserveObject(fn);
    R_PreserveObject(env);

    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs, (size_t) n_devs, r_meta_split_state_trampoline, ud);
    if (meta_dev == NULL) {
        R_ReleaseObject(fn);
        R_ReleaseObject(env);
        free(ud);
        Rf_error("ggml_backend_meta_device() returned NULL");
    }

    // Wrap in two XPtrs: outer (returned) holds the device; inner holds ud and
    // its finalizer. We attach the ud-XPtr as the device-XPtr's tag so it lives
    // exactly as long as the device-XPtr.
    SEXP ud_xp = PROTECT(R_MakeExternalPtr(ud, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ud_xp, r_meta_callback_ud_finalizer, TRUE);

    SEXP dev_xp = PROTECT(R_MakeExternalPtr(meta_dev, ud_xp, R_NilValue));

    UNPROTECT(2);
    return dev_xp;
}

// ag_buffer lifetime. The handle owns no native allocation. Its tag is the
// wrapper's weak reference and its private raw storage survives finalization
// of the weak key. Only the R thread can change these two bytes.
enum { AG_HOST, AG_DEVICE, AG_RELEASED };
enum { AG_LOCATION, AG_PINNED, AG_STATE_SIZE };

static Rbyte * ag_buffer_state(SEXP handle) {
    if (TYPEOF(handle) != EXTPTRSXP ||
        TYPEOF(R_ExternalPtrTag(handle)) != WEAKREFSXP)
        Rf_error("Invalid ag_buffer handle");
    SEXP state = R_ExternalPtrProtected(handle);
    if (TYPEOF(state) != RAWSXP || XLENGTH(state) != AG_STATE_SIZE)
        Rf_error("Invalid ag_buffer state");
    return RAW(state);
}

SEXP R_ag_buffer_handle(SEXP owner, SEXP finalizer) {
    SEXP state = PROTECT(Rf_allocVector(RAWSXP, AG_STATE_SIZE));
    RAW(state)[AG_LOCATION] = AG_HOST;
    RAW(state)[AG_PINNED] = 0;
    SEXP weak = PROTECT(R_MakeWeakRef(owner, R_NilValue, finalizer, TRUE));
    SEXP handle = PROTECT(R_MakeExternalPtr(NULL, weak, state));
    UNPROTECT(3);
    return handle;
}

SEXP R_ag_buffer_activate(SEXP handle) {
    Rbyte * state = ag_buffer_state(handle);
    if (state[AG_LOCATION] != AG_HOST || state[AG_PINNED])
        Rf_error("ag_buffer: cannot activate this buffer");
    state[AG_LOCATION] = AG_DEVICE;
    return R_NilValue;
}

SEXP R_ag_buffer_pinned(SEXP handle) {
    return Rf_ScalarLogical(ag_buffer_state(handle)[AG_PINNED]);
}

// All paths (host transfer, explicit free, wrapper finalizer) converge here.
// Validate before committing. No allocating R calls between the state change
// and destruction. Clear the aliases used by the generic C finalizers too.
SEXP R_ag_buffer_finish(SEXP handle, SEXP buf, SEXP ctx, SEXP tensor, SEXP release) {
    Rbyte * state = ag_buffer_state(handle);
    const int final = Rf_asLogical(release);
    if (state[AG_LOCATION] == AG_RELEASED) return R_NilValue;
    if (final && state[AG_PINNED])
        Rf_error("ag_buffer: cannot free a buffer during transfer");
    if (state[AG_LOCATION] == AG_DEVICE) {
        ggml_backend_buffer_t b = r_ptr_freeable(buf, "buffer");
        struct ggml_context * c = (struct ggml_context *) r_ptr_freeable(ctx, "context");
        (void) r_ptr_freeable(tensor, "tensor");
        state[AG_LOCATION] = final ? AG_RELEASED : AG_HOST;
        R_ClearExternalPtr(tensor);
        R_ClearExternalPtr(buf);
        R_ClearExternalPtr(ctx);
        if (b) ggml_backend_buffer_free(b);
        if (c) ggml_free(c);
    } else if (final) {
        state[AG_LOCATION] = AG_RELEASED;
    }
    return R_NilValue;
}

struct ag_rescue {
    SEXP handles, owners, live, call;
};

static SEXP ag_rescue_run(void * data) {
    struct ag_rescue * r = (struct ag_rescue *) data;
    for (R_xlen_t i = 0; i < XLENGTH(r->handles); ++i) {
        SEXP h = VECTOR_ELT(r->handles, i);
        Rbyte * state = ag_buffer_state(h);
        if (state[AG_PINNED]) Rf_error("ag_buffer: nested device switch");
        SEXP owner = R_WeakRefKey(R_ExternalPtrTag(h));
        SET_VECTOR_ELT(r->owners, i, owner);
        LOGICAL(r->live)[i] = owner != R_NilValue && state[AG_LOCATION] == AG_DEVICE;
        if (LOGICAL(r->live)[i]) state[AG_PINNED] = 1;
    }
    return Rf_eval(r->call, R_GlobalEnv);
}

static void ag_rescue_cleanup(void * data) {
    struct ag_rescue * r = (struct ag_rescue *) data;
    for (R_xlen_t i = 0; i < XLENGTH(r->handles); ++i) {
        if (VECTOR_ELT(r->owners, i) != R_NilValue)
            ag_buffer_state(VECTOR_ELT(r->handles, i))[AG_PINNED] = 0;
    }
}

SEXP R_ag_buffer_rescue(SEXP handles, SEXP transfer) {
    if (TYPEOF(handles) != VECSXP || TYPEOF(transfer) != CLOSXP)
        Rf_error("Invalid ag_buffer rescue arguments");
    const R_xlen_t n = XLENGTH(handles);
    SEXP owners = PROTECT(Rf_allocVector(VECSXP, n));
    SEXP live = PROTECT(Rf_allocVector(LGLSXP, n));
    SEXP call = PROTECT(Rf_lang2(transfer, live));
    struct ag_rescue r = { handles, owners, live, call };
    // Only the mask reaches R. A captured traceback cannot retain the owners.
    // On non-local exit R restores the protection stack after cleanup.
    R_ExecWithCleanup(ag_rescue_run, &r, ag_rescue_cleanup, &r);
    UNPROTECT(3);
    return R_NilValue;
}
