#include <R.h>
#include <Rinternals.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"
#include "r_ptr_check.h"
#include "r_ggml_log.h"

#ifdef _OPENMP
#undef match  // R defines 'match' macro that conflicts with OpenMP pragma
#include <omp.h>
#endif

// r_interface_custom.c -- CPU-only guard for GGML_OP_CUSTOM nodes.
extern const char * ggmlR_custom_check_backend(struct ggml_cgraph * graph,
                                               ggml_backend_t backend);

// ============================================================================
// Graph-based Operations - These create computation nodes
// ============================================================================

SEXP R_ggml_add(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    
    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }
    
    // Create computation node (does NOT execute yet)
    struct ggml_tensor * result = ggml_add(ctx, a, b);
    
    if (result == NULL) {
        error("Failed to create add operation");
    }
    
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_sub(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    
    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }
    
    struct ggml_tensor * result = ggml_sub(ctx, a, b);
    
    if (result == NULL) {
        error("Failed to create sub operation");
    }
    
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_mul(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    
    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }
    
    struct ggml_tensor * result = ggml_mul(ctx, a, b);
    
    if (result == NULL) {
        error("Failed to create mul operation");
    }
    
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_div(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    
    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }
    
    struct ggml_tensor * result = ggml_div(ctx, a, b);
    
    if (result == NULL) {
        error("Failed to create div operation");
    }
    
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_mul_mat(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    // Matrix multiplication: result = a * b
    struct ggml_tensor * result = ggml_mul_mat(ctx, a, b);

    if (result == NULL) {
        error("Failed to create mul_mat operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ggml_dup - Copy tensor (graph operation)
SEXP R_ggml_dup(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_dup(ctx, a);

    if (result == NULL) {
        error("Failed to create dup operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ggml_add1 - Add scalar (1-element tensor) to tensor
SEXP R_ggml_add1(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_add1(ctx, a, b);

    if (result == NULL) {
        error("Failed to create add1 operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ggml_sgn - Sign function: sgn(x) = -1 if x < 0, 0 if x == 0, 1 if x > 0
SEXP R_ggml_sgn(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_sgn(ctx, a);

    if (result == NULL) {
        error("Failed to create sgn operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ggml_step - Step function: step(x) = 0 if x <= 0, 1 if x > 0
SEXP R_ggml_step(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_step(ctx, a);

    if (result == NULL) {
        error("Failed to create step operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Graph Building and Execution
// ============================================================================

// Build a forward graph that also reserves room for gradients.
//
// R_ggml_build_forward_expand() below goes through ggml_new_graph(), which is
// hardcoded to grads = false, so the graph it returns has cgraph->grads == NULL
// and ggml_build_backward_expand() asserts on it. That made
// R_ggml_build_backward_expand() unreachable from R for any input at all --
// registered, but impossible to call successfully. This is the entry point that
// makes it reachable.
//
// `graph_size` is the node capacity; the backward pass adds nodes on top of the
// forward ones, so it must be larger than a forward-only graph would need.
SEXP R_ggml_build_forward_expand_grads(SEXP ctx_ptr, SEXP tensor_ptr, SEXP graph_size) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * tensor = (struct ggml_tensor *) r_ptr_required(tensor_ptr, "tensor");

    const int size = asInteger(graph_size);
    if (size <= 0) {
        error("graph_size must be a positive integer");
    }

    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, (size_t) size, true);
    if (graph == NULL) {
        error("Failed to create computation graph (context memory pool too small?)");
    }

    ggml_build_forward_expand(graph, tensor);

    return R_MakeExternalPtr(graph, R_NilValue, R_NilValue);
}

// ---- graphs sized for their work ------------------------------------------
//
// ggml_new_graph() holds GGML_DEFAULT_GRAPH_SIZE = 8192 nodes, and an unrolled
// loop (an LSTM over 128 steps with its backward) needs more; the overflow is
// a GGML_ASSERT in ggml_visit_parents_graph. The ag_* graphs are therefore
// built at the size of the work: the number of distinct tensors reachable from
// the roots through src[] -- what ggml_build_forward_expand visits -- bounds
// both the node and the leaf count, and the hash set (2x that) holds them.
// Counted iteratively: ggml's own visit is recursive, and the count must not
// be what overflows the stack first.

typedef struct { const void ** keys; size_t cap; size_t n; } rg_pset;

static size_t rg_hash(const void * p, size_t cap) {
    uintptr_t x = (uintptr_t) p;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
    return (size_t) x & (cap - 1);
}

// 1 if p was new, 0 if seen, -1 when out of memory
static int rg_pset_add(rg_pset * s, const void * p) {
    if (2 * (s->n + 1) > s->cap) {
        size_t nc = s->cap ? 2 * s->cap : 1024;
        const void ** nk = (const void **) calloc(nc, sizeof(void *));
        if (nk == NULL) return -1;
        for (size_t i = 0; i < s->cap; i++) {
            if (s->keys[i] == NULL) continue;
            size_t h = rg_hash(s->keys[i], nc);
            while (nk[h] != NULL) h = (h + 1) & (nc - 1);
            nk[h] = s->keys[i];
        }
        free(s->keys);
        s->keys = nk;
        s->cap = nc;
    }
    size_t h = rg_hash(p, s->cap);
    while (s->keys[h] != NULL) {
        if (s->keys[h] == p) return 0;
        h = (h + 1) & (s->cap - 1);
    }
    s->keys[h] = p;
    s->n++;
    return 1;
}

// Number of distinct tensors reachable from a list of tensor pointers.
SEXP R_ggml_graph_count_reachable(SEXP roots) {
    if (!isNewList(roots)) error("roots must be a list of tensor pointers");
    R_xlen_t nr = XLENGTH(roots);
    for (R_xlen_t i = 0; i < nr; i++) {
        if (R_ExternalPtrAddr(VECTOR_ELT(roots, i)) == NULL)
            error("root %d is a NULL tensor pointer", (int) i + 1);
    }
    rg_pset seen = { NULL, 0, 0 };
    size_t st_cap = 1024, st_n = 0;
    struct ggml_tensor ** st = (struct ggml_tensor **) malloc(st_cap * sizeof(*st));
    if (st == NULL) error("out of memory counting graph nodes");
    int oom = 0;
    for (R_xlen_t i = 0; i < nr && !oom; i++) {
        st_n = 0;
        st[st_n++] = (struct ggml_tensor *) R_ExternalPtrAddr(VECTOR_ELT(roots, i));
        while (st_n > 0 && !oom) {
            struct ggml_tensor * t = st[--st_n];
            int added = rg_pset_add(&seen, t);
            if (added < 0) { oom = 1; break; }
            if (added == 0) continue;
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                if (t->src[k] == NULL) continue;
                if (st_n == st_cap) {
                    struct ggml_tensor ** ns =
                        (struct ggml_tensor **) realloc(st, 2 * st_cap * sizeof(*st));
                    if (ns == NULL) { oom = 1; break; }
                    st = ns;
                    st_cap *= 2;
                }
                st[st_n++] = t->src[k];
            }
        }
    }
    size_t n = seen.n;
    free(st);
    free(seen.keys);
    if (oom) error("out of memory counting graph nodes");
    return ScalarReal((double) n);
}

// Compare the recursive (upstream reference) and the iterative graph traversal
// on the same roots (src/ggml-graph.c, ggmlr_graph_visit_selfcheck; the
// iterative one is a DIVERGENCE from upstream). Used by the heavy test
// tests/testthat/test-graph-visit-iterative.R. `compute`
// is one logical per root (FALSE = ggml_build_forward_order), `order` the
// cgraph eval order (0 left-to-right, 1 right-to-left). The context must hold
// three graphs of `size`. Returns "ok nodes=N leafs=L" or the first difference.
extern int ggmlr_graph_visit_selfcheck(struct ggml_context * ctx, struct ggml_tensor ** roots,
                                       const int * compute, int n_roots, int order, size_t size,
                                       char * msg, size_t msg_len, int * n_nodes, int * n_leafs);

SEXP R_ggml_graph_visit_selfcheck(SEXP ctx_ptr, SEXP roots, SEXP compute, SEXP order, SEXP size_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    if (ctx == NULL) error("Invalid context pointer");
    if (!isNewList(roots) || XLENGTH(roots) < 1) error("roots must be a non-empty list of tensor pointers");
    int nr = (int) XLENGTH(roots);
    if (!isLogical(compute) || XLENGTH(compute) != nr) error("compute must be one logical per root");
    double size = asReal(size_sexp);
    if (!(size >= 1)) error("graph size must be >= 1");
    struct ggml_tensor ** rt = (struct ggml_tensor **) R_alloc((size_t) nr, sizeof(*rt));
    for (int i = 0; i < nr; i++) {
        rt[i] = (struct ggml_tensor *) R_ExternalPtrAddr(VECTOR_ELT(roots, i));
        if (rt[i] == NULL) error("root %d is a NULL tensor pointer", i + 1);
    }
    char msg[256];
    int n_nodes = 0, n_leafs = 0;
    int rc = ggmlr_graph_visit_selfcheck(ctx, rt, LOGICAL(compute), nr, asInteger(order),
                                         (size_t) size, msg, sizeof(msg), &n_nodes, &n_leafs);
    char out[320];
    if (rc == 0) snprintf(out, sizeof(out), "ok nodes=%d leafs=%d", n_nodes, n_leafs);
    else         snprintf(out, sizeof(out), "MISMATCH: %s", msg);
    return mkString(out);
}

// Bytes a graph of `size` nodes takes in its context (no gradients).
SEXP R_ggml_graph_overhead_custom(SEXP size_sexp, SEXP grads_sexp) {
    double size = asReal(size_sexp);
    if (!(size >= 1)) error("graph size must be >= 1");
    return ScalarReal((double) ggml_graph_overhead_custom((size_t) size, asLogical(grads_sexp)));
}

// ggml_build_forward_expand into a graph of `size` nodes (no gradients); the
// context must hold ggml_graph_overhead_custom(size, FALSE).
SEXP R_ggml_build_forward_expand_sized(SEXP ctx_ptr, SEXP tensor_ptr, SEXP size_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (ctx == NULL || tensor == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }
    double size = asReal(size_sexp);
    if (!(size >= 1)) error("graph size must be >= 1");
    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, (size_t) size, false);
    if (graph == NULL) {
        error("Failed to create computation graph");
    }
    ggml_build_forward_expand(graph, tensor);
    return R_MakeExternalPtr(graph, R_NilValue, R_NilValue);
}

SEXP R_ggml_build_forward_expand(SEXP ctx_ptr, SEXP tensor_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    
    if (ctx == NULL || tensor == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }
    
    // Create computation graph
    struct ggml_cgraph * graph = ggml_new_graph(ctx);

    if (graph == NULL) {
        error("Failed to create computation graph");
    }

    // Build forward pass by expanding from the output tensor
    ggml_build_forward_expand(graph, tensor);

    SEXP ret = R_MakeExternalPtr(graph, R_NilValue, R_NilValue);
    return ret;
}

// Add another root to an EXISTING graph.
//
// R_ggml_build_forward_expand() above always allocates a fresh graph, so it can
// only ever express a single root. A model with several independent output
// branches (e.g. a multi-input functional model where the outputs share a layer
// but not an input) needs every output expanded into the SAME graph -- an output
// that is unreachable from the one root never enters the graph, so the scheduler
// never assigns it a buffer and reading it back fails.
//
// This wraps upstream ggml_build_forward_expand(cgraph, tensor), which appends
// the tensor and its ancestors to a graph that already exists.
SEXP R_ggml_graph_expand(SEXP graph_ptr, SEXP tensor_ptr) {
    struct ggml_cgraph * graph = (struct ggml_cgraph *) r_ptr_required(graph_ptr, "graph");
    struct ggml_tensor * tensor = (struct ggml_tensor *) r_ptr_required(tensor_ptr, "tensor");

    ggml_build_forward_expand(graph, tensor);
    return R_NilValue;
}

// ggml 0.27: add the tensor and its parents in order, without marking them for
// compute (the flag is set once a computing node reaches them).
SEXP R_ggml_graph_order(SEXP graph_ptr, SEXP tensor_ptr) {
    struct ggml_cgraph * graph = (struct ggml_cgraph *) r_ptr_required(graph_ptr, "graph");
    struct ggml_tensor * tensor = (struct ggml_tensor *) r_ptr_required(tensor_ptr, "tensor");

    ggml_build_forward_order(graph, tensor);
    return R_NilValue;
}

// Global thread count for backend (default: use all available via OpenMP)
static int g_n_threads = 0;

void ggmlR_set_n_threads(int n) {
    g_n_threads = n;
}

int ggmlR_get_n_threads(void) {
    if (g_n_threads <= 0) {
        #ifdef _OPENMP
        return omp_get_max_threads();
        #else
        return 1;
        #endif
    }
    return g_n_threads;
}

SEXP R_ggml_graph_compute(SEXP ctx_ptr, SEXP graph_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);

    if (ctx == NULL || graph == NULL) {
        error("Invalid pointer (context or graph is NULL)");
    }

    // Create CPU backend for computation
    ggml_backend_t backend = ggml_backend_cpu_init();
    if (backend == NULL) {
        error("Failed to initialize CPU backend");
    }

    // Set number of threads for the backend
    int n_threads = ggmlR_get_n_threads();
    ggml_backend_cpu_set_n_threads(backend, n_threads);

    // Compute the graph
    enum ggml_status status = ggml_backend_graph_compute(backend, graph);

    // Free backend
    ggml_backend_free(backend);

    if (status != GGML_STATUS_SUCCESS) {
        error("Graph computation failed with status: %d", status);
    }

    return R_NilValue;
}

// ============================================================================
// Graph Information Functions
// ============================================================================

SEXP R_ggml_graph_n_nodes(SEXP graph_ptr) {
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);
    
    if (graph == NULL) {
        error("Invalid graph pointer");
    }
    
    int n_nodes = ggml_graph_n_nodes(graph);
    return ScalarInteger(n_nodes);
}

SEXP R_ggml_graph_print(SEXP graph_ptr) {
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);

    if (graph == NULL) {
        error("Invalid graph pointer");
    }

    ggml_graph_print(graph);
    return R_NilValue;
}

SEXP R_ggml_graph_reset(SEXP graph_ptr) {
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);

    if (graph == NULL) {
        error("Invalid graph pointer");
    }
    // ggml_graph_reset() asserts on cgraph->grads, and a failed GGML_ASSERT
    // aborts the R process. Report it instead.
    if (graph->grads == NULL) {
        error("This graph carries no gradient storage, so there is nothing to "
              "reset. Build it with ggml_build_forward_expand_grads().");
    }

    ggml_graph_reset(graph);
    return R_NilValue;
}

SEXP R_ggml_graph_node(SEXP graph_ptr, SEXP i) {
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);

    if (graph == NULL) {
        error("Invalid graph pointer");
    }

    int index = asInteger(i);
    struct ggml_tensor * node = ggml_graph_node(graph, index);

    if (node == NULL) {
        error("Invalid node index");
    }

    return R_MakeExternalPtr(node, R_NilValue, R_NilValue);
}

// Diagnostic: every node of a graph with its op, name, shape and its first
// three sources -- each as the 1-based index of the node that produced it (0 when
// the source is a leaf, i.e. not a node of this graph; NA when absent) and that
// source's op. Enough to read the DAG from R (chains of SCALE, REPEAT feeding a
// MUL, CONT after TRANSPOSE) without a src accessor per tensor.
SEXP R_ggml_graph_dump(SEXP graph_ptr) {
    struct ggml_cgraph * graph = (struct ggml_cgraph *) r_ptr_required(graph_ptr, "graph");
    const int n = ggml_graph_n_nodes(graph);
    const int NSRC = 3;

    SEXP op   = PROTECT(allocVector(STRSXP, n));
    SEXP name = PROTECT(allocVector(STRSXP, n));
    SEXP ne   = PROTECT(allocMatrix(REALSXP, n, 4));
    SEXP sidx = PROTECT(allocMatrix(INTSXP, n, NSRC));
    SEXP sop  = PROTECT(allocMatrix(STRSXP, n, NSRC));

    for (int i = 0; i < n; i++) {
        struct ggml_tensor * t = ggml_graph_node(graph, i);
        SET_STRING_ELT(op, i, mkChar(ggml_op_desc(t)));
        SET_STRING_ELT(name, i, mkChar(t->name));
        for (int d = 0; d < 4; d++) REAL(ne)[i + d * n] = (double) t->ne[d];
        for (int s = 0; s < NSRC; s++) {
            struct ggml_tensor * src = t->src[s];
            int idx = NA_INTEGER;
            const char * desc = "";
            if (src != NULL) {
                idx = 0;
                for (int j = 0; j < i; j++) {
                    if (ggml_graph_node(graph, j) == src) { idx = j + 1; break; }
                }
                desc = src->op == GGML_OP_NONE ? "LEAF" : ggml_op_desc(src);
            }
            INTEGER(sidx)[i + s * n] = idx;
            SET_STRING_ELT(sop, i + s * n, mkChar(desc));
        }
    }

    SEXP out = PROTECT(allocVector(VECSXP, 5));
    SET_VECTOR_ELT(out, 0, op);
    SET_VECTOR_ELT(out, 1, name);
    SET_VECTOR_ELT(out, 2, ne);
    SET_VECTOR_ELT(out, 3, sidx);
    SET_VECTOR_ELT(out, 4, sop);
    SEXP nms = PROTECT(allocVector(STRSXP, 5));
    SET_STRING_ELT(nms, 0, mkChar("op"));
    SET_STRING_ELT(nms, 1, mkChar("name"));
    SET_STRING_ELT(nms, 2, mkChar("ne"));
    SET_STRING_ELT(nms, 3, mkChar("src_index"));
    SET_STRING_ELT(nms, 4, mkChar("src_op"));
    setAttrib(out, R_NamesSymbol, nms);
    UNPROTECT(7);
    return out;
}

SEXP R_ggml_graph_overhead(void) {
    size_t overhead = ggml_graph_overhead();
    return ScalarReal((double) overhead);
}

SEXP R_ggml_graph_get_tensor(SEXP graph_ptr, SEXP name) {
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);

    if (graph == NULL) {
        error("Invalid graph pointer");
    }

    const char * tensor_name = CHAR(STRING_ELT(name, 0));
    struct ggml_tensor * tensor = ggml_graph_get_tensor(graph, tensor_name);

    if (tensor == NULL) {
        return R_NilValue;  // Return NULL if not found
    }

    return R_MakeExternalPtr(tensor, R_NilValue, R_NilValue);
}

// ============================================================================
// Activation Functions
// ============================================================================

SEXP R_ggml_relu(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    
    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }
    
    struct ggml_tensor * result = ggml_relu(ctx, a);
    
    if (result == NULL) {
        error("Failed to create relu operation");
    }
    
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_gelu(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    
    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }
    
    struct ggml_tensor * result = ggml_gelu(ctx, a);
    
    if (result == NULL) {
        error("Failed to create gelu operation");
    }
    
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_silu(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    
    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }
    
    struct ggml_tensor * result = ggml_silu(ctx, a);
    
    if (result == NULL) {
        error("Failed to create silu operation");
    }
    
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_tanh(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    
    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }
    
    struct ggml_tensor * result = ggml_tanh(ctx, a);
    
    if (result == NULL) {
        error("Failed to create tanh operation");
    }
    
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Normalization Functions  
// ============================================================================

SEXP R_ggml_norm(SEXP ctx_ptr, SEXP a_ptr, SEXP eps) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    float epsilon = (float) asReal(eps);
    
    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }
    
    struct ggml_tensor * result = ggml_norm(ctx, a, epsilon);
    
    if (result == NULL) {
        error("Failed to create norm operation");
    }
    
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_rms_norm(SEXP ctx_ptr, SEXP a_ptr, SEXP eps) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    float epsilon = (float) asReal(eps);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_rms_norm(ctx, a, epsilon);

    if (result == NULL) {
        error("Failed to create rms_norm operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_norm_inplace(SEXP ctx_ptr, SEXP a_ptr, SEXP eps) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    float epsilon = (float) asReal(eps);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_norm_inplace(ctx, a, epsilon);

    if (result == NULL) {
        error("Failed to create norm_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_rms_norm_inplace(SEXP ctx_ptr, SEXP a_ptr, SEXP eps) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    float epsilon = (float) asReal(eps);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_rms_norm_inplace(ctx, a, epsilon);

    if (result == NULL) {
        error("Failed to create rms_norm_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Group Normalization - used in stable-diffusion
SEXP R_ggml_group_norm(SEXP ctx_ptr, SEXP a_ptr, SEXP n_groups_sexp, SEXP eps) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    int n_groups = asInteger(n_groups_sexp);
    float epsilon = (float) asReal(eps);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_group_norm(ctx, a, n_groups, epsilon);

    if (result == NULL) {
        error("Failed to create group_norm operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_group_norm_inplace(SEXP ctx_ptr, SEXP a_ptr, SEXP n_groups_sexp, SEXP eps) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    int n_groups = asInteger(n_groups_sexp);
    float epsilon = (float) asReal(eps);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_group_norm_inplace(ctx, a, n_groups, epsilon);

    if (result == NULL) {
        error("Failed to create group_norm_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// L2 Normalization - used in RWKV v7
SEXP R_ggml_l2_norm(SEXP ctx_ptr, SEXP a_ptr, SEXP eps) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    float epsilon = (float) asReal(eps);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_l2_norm(ctx, a, epsilon);

    if (result == NULL) {
        error("Failed to create l2_norm operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_l2_norm_inplace(SEXP ctx_ptr, SEXP a_ptr, SEXP eps) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    float epsilon = (float) asReal(eps);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_l2_norm_inplace(ctx, a, epsilon);

    if (result == NULL) {
        error("Failed to create l2_norm_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// RMS Norm backward - for training
SEXP R_ggml_rms_norm_back(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP eps) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    float epsilon = (float) asReal(eps);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_rms_norm_back(ctx, a, b, epsilon);

    if (result == NULL) {
        error("Failed to create rms_norm_back operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Layer Norm backward - for training
SEXP R_ggml_norm_back(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP eps) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    float epsilon = (float) asReal(eps);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_norm_back(ctx, a, b, epsilon);

    if (result == NULL) {
        error("Failed to create norm_back operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Softmax
// ============================================================================

SEXP R_ggml_soft_max(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_soft_max(ctx, a);

    if (result == NULL) {
        error("Failed to create softmax operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_soft_max_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_soft_max_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create soft_max_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Extended softmax: fused soft_max(a*scale + mask*(ALiBi slope))
// mask: optional attention mask (F16 or F32), NULL for no mask
// scale: scaling factor (usually 1/sqrt(head_dim))
// max_bias: maximum ALiBi bias, 0.0 for no ALiBi
SEXP R_ggml_soft_max_ext(SEXP ctx_ptr, SEXP a_ptr, SEXP mask_ptr,
                          SEXP scale_sexp, SEXP max_bias_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * a = (struct ggml_tensor *) r_ptr_required(a_ptr, "tensor");
    struct ggml_tensor * mask = (struct ggml_tensor *) r_ptr_or_null(mask_ptr, "mask");
    float scale = (float) asReal(scale_sexp);
    float max_bias = (float) asReal(max_bias_sexp);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_soft_max_ext(ctx, a, mask, scale, max_bias);

    if (result == NULL) {
        error("Failed to create soft_max_ext operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Extended softmax inplace (returns view of a)
SEXP R_ggml_soft_max_ext_inplace(SEXP ctx_ptr, SEXP a_ptr, SEXP mask_ptr,
                                  SEXP scale_sexp, SEXP max_bias_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * a = (struct ggml_tensor *) r_ptr_required(a_ptr, "tensor");
    struct ggml_tensor * mask = (struct ggml_tensor *) r_ptr_or_null(mask_ptr, "mask");
    float scale = (float) asReal(scale_sexp);
    float max_bias = (float) asReal(max_bias_sexp);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_soft_max_ext_inplace(ctx, a, mask, scale, max_bias);

    if (result == NULL) {
        error("Failed to create soft_max_ext_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Basic Operations - Extended
// ============================================================================

SEXP R_ggml_transpose(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_transpose(ctx, a);

    if (result == NULL) {
        error("Failed to create transpose operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_sum(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_sum(ctx, a);

    if (result == NULL) {
        error("Failed to create sum operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_sum_rows(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_sum_rows(ctx, a);

    if (result == NULL) {
        error("Failed to create sum_rows operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_mean(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_mean(ctx, a);

    if (result == NULL) {
        error("Failed to create mean operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_argmax(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_argmax(ctx, a);

    if (result == NULL) {
        error("Failed to create argmax operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_repeat(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_repeat(ctx, a, b);

    if (result == NULL) {
        error("Failed to create repeat operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Additional Activations
// ============================================================================

SEXP R_ggml_sigmoid(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_sigmoid(ctx, a);

    if (result == NULL) {
        error("Failed to create sigmoid operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_gelu_quick(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_gelu_quick(ctx, a);

    if (result == NULL) {
        error("Failed to create gelu_quick operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_elu(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_elu(ctx, a);

    if (result == NULL) {
        error("Failed to create elu operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_leaky_relu(SEXP ctx_ptr, SEXP a_ptr, SEXP negative_slope_sexp, SEXP inplace_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    float negative_slope = (float) asReal(negative_slope_sexp);
    bool inplace = asLogical(inplace_sexp);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_leaky_relu(ctx, a, negative_slope, inplace);

    if (result == NULL) {
        error("Failed to create leaky_relu operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_hardswish(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_hardswish(ctx, a);

    if (result == NULL) {
        error("Failed to create hardswish operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_hardsigmoid(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_hardsigmoid(ctx, a);

    if (result == NULL) {
        error("Failed to create hardsigmoid operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_softplus(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_softplus(ctx, a);

    if (result == NULL) {
        error("Failed to create softplus operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_gelu_erf(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_gelu_erf(ctx, a);

    if (result == NULL) {
        error("Failed to create gelu_erf operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// View/Reshape Operations
// ============================================================================

SEXP R_ggml_view_tensor(SEXP ctx_ptr, SEXP src_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * src = (struct ggml_tensor *) R_ExternalPtrAddr(src_ptr);

    if (ctx == NULL || src == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_view_tensor(ctx, src);

    if (result == NULL) {
        error("Failed to create view tensor");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_reshape_1d(SEXP ctx_ptr, SEXP a_ptr, SEXP ne0) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int64_t n0 = (int64_t) asReal(ne0);
    struct ggml_tensor * result = ggml_reshape_1d(ctx, a, n0);

    if (result == NULL) {
        error("Failed to reshape to 1D");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_reshape_2d(SEXP ctx_ptr, SEXP a_ptr, SEXP ne0, SEXP ne1) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int64_t n0 = (int64_t) asReal(ne0);
    int64_t n1 = (int64_t) asReal(ne1);
    struct ggml_tensor * result = ggml_reshape_2d(ctx, a, n0, n1);

    if (result == NULL) {
        error("Failed to reshape to 2D");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_reshape_3d(SEXP ctx_ptr, SEXP a_ptr, SEXP ne0, SEXP ne1, SEXP ne2) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int64_t n0 = (int64_t) asReal(ne0);
    int64_t n1 = (int64_t) asReal(ne1);
    int64_t n2 = (int64_t) asReal(ne2);
    struct ggml_tensor * result = ggml_reshape_3d(ctx, a, n0, n1, n2);

    if (result == NULL) {
        error("Failed to reshape to 3D");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_reshape_4d(SEXP ctx_ptr, SEXP a_ptr, SEXP ne0, SEXP ne1, SEXP ne2, SEXP ne3) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int64_t n0 = (int64_t) asReal(ne0);
    int64_t n1 = (int64_t) asReal(ne1);
    int64_t n2 = (int64_t) asReal(ne2);
    int64_t n3 = (int64_t) asReal(ne3);
    struct ggml_tensor * result = ggml_reshape_4d(ctx, a, n0, n1, n2, n3);

    if (result == NULL) {
        error("Failed to reshape to 4D");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_reshape_5d(SEXP ctx_ptr, SEXP a_ptr, SEXP ne0, SEXP ne1, SEXP ne2, SEXP ne3, SEXP ne4) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int64_t n0 = (int64_t) asReal(ne0);
    int64_t n1 = (int64_t) asReal(ne1);
    int64_t n2 = (int64_t) asReal(ne2);
    int64_t n3 = (int64_t) asReal(ne3);
    int64_t n4 = (int64_t) asReal(ne4);
    struct ggml_tensor * result = ggml_reshape_5d(ctx, a, n0, n1, n2, n3, n4);

    if (result == NULL) {
        error("Failed to reshape to 5D");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_permute(SEXP ctx_ptr, SEXP a_ptr, SEXP axis0, SEXP axis1, SEXP axis2, SEXP axis3) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int ax0 = asInteger(axis0);
    int ax1 = asInteger(axis1);
    int ax2 = asInteger(axis2);
    int ax3 = asInteger(axis3);

    struct ggml_tensor * result = ggml_permute(ctx, a, ax0, ax1, ax2, ax3);

    if (result == NULL) {
        error("Failed to permute tensor");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_cont(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_cont(ctx, a);

    if (result == NULL) {
        error("Failed to make contiguous");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Tensor Info Functions
// ============================================================================

SEXP R_ggml_n_dims(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    int n = ggml_n_dims(tensor);
    return ScalarInteger(n);
}

SEXP R_ggml_is_contiguous(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    bool result = ggml_is_contiguous(tensor);
    return ScalarLogical(result);
}

SEXP R_ggml_is_transposed(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    bool result = ggml_is_transposed(tensor);
    return ScalarLogical(result);
}

SEXP R_ggml_is_permuted(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    bool result = ggml_is_permuted(tensor);
    return ScalarLogical(result);
}

SEXP R_ggml_tensor_shape(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    SEXP result = PROTECT(allocVector(REALSXP, 4));
    double * data = REAL(result);
    data[0] = (double) tensor->ne[0];
    data[1] = (double) tensor->ne[1];
    data[2] = (double) tensor->ne[2];
    data[3] = (double) tensor->ne[3];

    UNPROTECT(1);
    return result;
}

SEXP R_ggml_tensor_type(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    return ScalarInteger((int) tensor->type);
}

// ============================================================================
// Mathematical Operations
// ============================================================================

SEXP R_ggml_sqr(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_sqr(ctx, a);

    if (result == NULL) {
        error("Failed to create sqr operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_sqrt(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_sqrt(ctx, a);

    if (result == NULL) {
        error("Failed to create sqrt operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_log(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_log(ctx, a);

    if (result == NULL) {
        error("Failed to create log operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_exp(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_exp(ctx, a);

    if (result == NULL) {
        error("Failed to create exp operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_abs(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_abs(ctx, a);

    if (result == NULL) {
        error("Failed to create abs operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_neg(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_neg(ctx, a);

    if (result == NULL) {
        error("Failed to create neg operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_sin(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_sin(ctx, a);

    if (result == NULL) {
        error("Failed to create sin operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_cos(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_cos(ctx, a);

    if (result == NULL) {
        error("Failed to create cos operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_scale(SEXP ctx_ptr, SEXP a_ptr, SEXP s) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    float scale = (float) asReal(s);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_scale(ctx, a, scale);

    if (result == NULL) {
        error("Failed to create scale operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// x = s * a + b. Adding a constant this way keeps the graph allocation-free:
// unlike ggml_add1 with ggml_new_f32, no data-carrying tensor is created, so it
// is usable inside a no_alloc context.
SEXP R_ggml_scale_bias(SEXP ctx_ptr, SEXP a_ptr, SEXP s, SEXP b) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    float scale = (float) asReal(s);
    float bias  = (float) asReal(b);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_scale_bias(ctx, a, scale, bias);

    if (result == NULL) {
        error("Failed to create scale_bias operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ggml_fill: a tensor of a's shape with every element c (a is only read for
// its shape and type).
SEXP R_ggml_fill(SEXP ctx_ptr, SEXP a_ptr, SEXP c) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }
    struct ggml_tensor * result = ggml_fill(ctx, a, (float) asReal(c));
    if (result == NULL) {
        error("Failed to create fill operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_clamp(SEXP ctx_ptr, SEXP a_ptr, SEXP min_val, SEXP max_val) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    float minv = (float) asReal(min_val);
    float maxv = (float) asReal(max_val);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_clamp(ctx, a, minv, maxv);

    if (result == NULL) {
        error("Failed to create clamp operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_clamp_inplace(SEXP ctx_ptr, SEXP a_ptr, SEXP min_val, SEXP max_val) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_clamp_inplace(ctx, a, (float) asReal(min_val), (float) asReal(max_val));
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_floor(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_floor(ctx, a);

    if (result == NULL) {
        error("Failed to create floor operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_ceil(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_ceil(ctx, a);

    if (result == NULL) {
        error("Failed to create ceil operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_round(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_round(ctx, a);

    if (result == NULL) {
        error("Failed to create round operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_expm1(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_expm1(ctx, a);

    if (result == NULL) {
        error("Failed to create expm1 operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_round_even(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_round_even(ctx, a);

    if (result == NULL) {
        error("Failed to create round_even operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_trunc(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_trunc(ctx, a);

    if (result == NULL) {
        error("Failed to create trunc operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_xielu(SEXP ctx_ptr, SEXP a_ptr, SEXP alpha_n, SEXP alpha_p, SEXP beta, SEXP eps) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_xielu(ctx, a, (float) asReal(alpha_n), (float) asReal(alpha_p),
                                             (float) asReal(beta), (float) asReal(eps));

    if (result == NULL) {
        error("Failed to create xielu operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// GLU (Gated Linear Unit) Operations
// ============================================================================

SEXP R_ggml_glu(SEXP ctx_ptr, SEXP a_ptr, SEXP op_sexp, SEXP swapped_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    enum ggml_glu_op op = (enum ggml_glu_op) asInteger(op_sexp);
    bool swapped = asLogical(swapped_sexp);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_glu(ctx, a, op, swapped);

    if (result == NULL) {
        error("Failed to create GLU operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_reglu(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_reglu(ctx, a);

    if (result == NULL) {
        error("Failed to create ReGLU operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_geglu(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_geglu(ctx, a);

    if (result == NULL) {
        error("Failed to create GeGLU operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_swiglu(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_swiglu(ctx, a);

    if (result == NULL) {
        error("Failed to create SwiGLU operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_geglu_quick(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_geglu_quick(ctx, a);

    if (result == NULL) {
        error("Failed to create GeGLU quick operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Split variants - separate gate and input tensors

SEXP R_ggml_glu_split(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP op_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    enum ggml_glu_op op = (enum ggml_glu_op) asInteger(op_sexp);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_glu_split(ctx, a, b, op);

    if (result == NULL) {
        error("Failed to create GLU split operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_reglu_split(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_reglu_split(ctx, a, b);

    if (result == NULL) {
        error("Failed to create ReGLU split operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_geglu_split(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_geglu_split(ctx, a, b);

    if (result == NULL) {
        error("Failed to create GeGLU split operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_swiglu_split(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_swiglu_split(ctx, a, b);

    if (result == NULL) {
        error("Failed to create SwiGLU split operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Row Operations
// ============================================================================

// Get rows from tensor by indices
// a: data tensor [n_embd, n_rows, ...]
// b: indices tensor (int32) [n_indices]
// Returns: [n_embd, n_indices, ...]
SEXP R_ggml_get_rows(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_get_rows(ctx, a, b);

    if (result == NULL) {
        error("Failed to create get_rows operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

/* ScatterElements, exposed so the op can be checked without a model.
 *
 * It had three independent defects at once -- a 4-dimension push constant
 * block against the 5-dimension struct the dispatcher sends, a pipeline
 * declaring a 12-byte push constant range against the 140 bytes actually
 * pushed, and a shader indexing only gl_GlobalInvocationID.x while the
 * dispatch spreads work over y -- and every one of them was found by running
 * a 45 MB detector end to end, minutes per attempt. All three are visible in
 * a graph of one node. */
SEXP R_ggml_scatter_elements(SEXP ctx_ptr, SEXP data_ptr, SEXP upd_ptr,
                             SEXP idx_ptr, SEXP reduction_sexp, SEXP axis_sexp) {
    struct ggml_context * ctx  = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor  * data = (struct ggml_tensor *) R_ExternalPtrAddr(data_ptr);
    struct ggml_tensor  * upd  = (struct ggml_tensor *) R_ExternalPtrAddr(upd_ptr);
    struct ggml_tensor  * idx  = (struct ggml_tensor *) R_ExternalPtrAddr(idx_ptr);

    if (ctx == NULL || data == NULL || upd == NULL || idx == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result =
        ggml_scatter_elements(ctx, data, upd, idx,
                              asInteger(reduction_sexp), asInteger(axis_sexp));

    if (result == NULL) {
        error("Failed to create scatter_elements operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Diagonal Masking Operations (for causal attention)
// ============================================================================

// Set elements above the diagonal to -INF
// n_past: number of past tokens (shifts the diagonal)
SEXP R_ggml_diag_mask_inf(SEXP ctx_ptr, SEXP a_ptr, SEXP n_past_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    int n_past = asInteger(n_past_sexp);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_diag_mask_inf(ctx, a, n_past);

    if (result == NULL) {
        error("Failed to create diag_mask_inf operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// In-place version - returns view(a)
SEXP R_ggml_diag_mask_inf_inplace(SEXP ctx_ptr, SEXP a_ptr, SEXP n_past_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    int n_past = asInteger(n_past_sexp);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_diag_mask_inf_inplace(ctx, a, n_past);

    if (result == NULL) {
        error("Failed to create diag_mask_inf_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Set elements above the diagonal to 0
SEXP R_ggml_diag_mask_zero(SEXP ctx_ptr, SEXP a_ptr, SEXP n_past_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    int n_past = asInteger(n_past_sexp);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_diag_mask_zero(ctx, a, n_past);

    if (result == NULL) {
        error("Failed to create diag_mask_zero operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// RoPE - Rotary Position Embedding
// ============================================================================

// Basic RoPE
// a: input tensor [n_embd, n_head, n_tokens, batch]
// b: position tensor (int32) [n_tokens]
// n_dims: number of dimensions to rotate (usually n_embd / n_head)
// mode: RoPE mode (0 = normal, 1 = neox style, etc.)
SEXP R_ggml_rope(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP n_dims_sexp, SEXP mode_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    int n_dims = asInteger(n_dims_sexp);
    int mode = asInteger(mode_sexp);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_rope(ctx, a, b, n_dims, mode);

    if (result == NULL) {
        error("Failed to create rope operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// In-place RoPE
SEXP R_ggml_rope_inplace(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP n_dims_sexp, SEXP mode_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    int n_dims = asInteger(n_dims_sexp);
    int mode = asInteger(mode_sexp);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_rope_inplace(ctx, a, b, n_dims, mode);

    if (result == NULL) {
        error("Failed to create rope_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Extended RoPE with frequency scaling (for context extension)
// c: optional frequency factors tensor (can be NULL)
// freq_base: base frequency (default 10000)
// freq_scale: frequency scale factor (1.0 = no scaling)
// ext_factor: extension factor for YaRN
// attn_factor: attention scale factor
// beta_fast, beta_slow: YaRN parameters
SEXP R_ggml_rope_ext(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP c_ptr,
                     SEXP n_dims_sexp, SEXP mode_sexp, SEXP n_ctx_orig_sexp,
                     SEXP freq_base_sexp, SEXP freq_scale_sexp,
                     SEXP ext_factor_sexp, SEXP attn_factor_sexp,
                     SEXP beta_fast_sexp, SEXP beta_slow_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * a = (struct ggml_tensor *) r_ptr_required(a_ptr, "tensor");
    struct ggml_tensor * b = (struct ggml_tensor *) r_ptr_required(b_ptr, "tensor");
    struct ggml_tensor * c = (struct ggml_tensor *) r_ptr_or_null(c_ptr, "freq factors");

    int n_dims = asInteger(n_dims_sexp);
    int mode = asInteger(mode_sexp);
    int n_ctx_orig = asInteger(n_ctx_orig_sexp);
    float freq_base = (float) asReal(freq_base_sexp);
    float freq_scale = (float) asReal(freq_scale_sexp);
    float ext_factor = (float) asReal(ext_factor_sexp);
    float attn_factor = (float) asReal(attn_factor_sexp);
    float beta_fast = (float) asReal(beta_fast_sexp);
    float beta_slow = (float) asReal(beta_slow_sexp);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_rope_ext(ctx, a, b, c, n_dims, mode, n_ctx_orig,
                                                 freq_base, freq_scale, ext_factor,
                                                 attn_factor, beta_fast, beta_slow);

    if (result == NULL) {
        error("Failed to create rope_ext operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Extended RoPE inplace (returns view of a)
SEXP R_ggml_rope_ext_inplace(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP c_ptr,
                              SEXP n_dims_sexp, SEXP mode_sexp, SEXP n_ctx_orig_sexp,
                              SEXP freq_base_sexp, SEXP freq_scale_sexp,
                              SEXP ext_factor_sexp, SEXP attn_factor_sexp,
                              SEXP beta_fast_sexp, SEXP beta_slow_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * a = (struct ggml_tensor *) r_ptr_required(a_ptr, "tensor");
    struct ggml_tensor * b = (struct ggml_tensor *) r_ptr_required(b_ptr, "tensor");
    struct ggml_tensor * c = (struct ggml_tensor *) r_ptr_or_null(c_ptr, "freq factors");

    int n_dims = asInteger(n_dims_sexp);
    int mode = asInteger(mode_sexp);
    int n_ctx_orig = asInteger(n_ctx_orig_sexp);
    float freq_base = (float) asReal(freq_base_sexp);
    float freq_scale = (float) asReal(freq_scale_sexp);
    float ext_factor = (float) asReal(ext_factor_sexp);
    float attn_factor = (float) asReal(attn_factor_sexp);
    float beta_fast = (float) asReal(beta_fast_sexp);
    float beta_slow = (float) asReal(beta_slow_sexp);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_rope_ext_inplace(ctx, a, b, c, n_dims, mode, n_ctx_orig,
                                                         freq_base, freq_scale, ext_factor,
                                                         attn_factor, beta_fast, beta_slow);

    if (result == NULL) {
        error("Failed to create rope_ext_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Multi-rope (MRoPE) for vision models
SEXP R_ggml_rope_multi(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP c_ptr,
                        SEXP n_dims_sexp, SEXP sections_sexp, SEXP mode_sexp,
                        SEXP n_ctx_orig_sexp, SEXP freq_base_sexp, SEXP freq_scale_sexp,
                        SEXP ext_factor_sexp, SEXP attn_factor_sexp,
                        SEXP beta_fast_sexp, SEXP beta_slow_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * a = (struct ggml_tensor *) r_ptr_required(a_ptr, "tensor");
    struct ggml_tensor * b = (struct ggml_tensor *) r_ptr_required(b_ptr, "tensor");
    struct ggml_tensor * c = (struct ggml_tensor *) r_ptr_or_null(c_ptr, "freq factors");

    int n_dims = asInteger(n_dims_sexp);
    int mode = asInteger(mode_sexp);
    int n_ctx_orig = asInteger(n_ctx_orig_sexp);
    float freq_base = (float) asReal(freq_base_sexp);
    float freq_scale = (float) asReal(freq_scale_sexp);
    float ext_factor = (float) asReal(ext_factor_sexp);
    float attn_factor = (float) asReal(attn_factor_sexp);
    float beta_fast = (float) asReal(beta_fast_sexp);
    float beta_slow = (float) asReal(beta_slow_sexp);

    // Parse sections array (must be length 4)
    int sections[4] = {0, 0, 0, 0};
    if (sections_sexp != R_NilValue && LENGTH(sections_sexp) >= 4) {
        int * sec_ptr = INTEGER(sections_sexp);
        for (int i = 0; i < 4; i++) {
            sections[i] = sec_ptr[i];
        }
    }

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_rope_multi(ctx, a, b, c, n_dims, sections, mode,
                                                   n_ctx_orig, freq_base, freq_scale,
                                                   ext_factor, attn_factor, beta_fast, beta_slow);

    if (result == NULL) {
        error("Failed to create rope_multi operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Multi-rope inplace
SEXP R_ggml_rope_multi_inplace(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP c_ptr,
                                SEXP n_dims_sexp, SEXP sections_sexp, SEXP mode_sexp,
                                SEXP n_ctx_orig_sexp, SEXP freq_base_sexp, SEXP freq_scale_sexp,
                                SEXP ext_factor_sexp, SEXP attn_factor_sexp,
                                SEXP beta_fast_sexp, SEXP beta_slow_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * a = (struct ggml_tensor *) r_ptr_required(a_ptr, "tensor");
    struct ggml_tensor * b = (struct ggml_tensor *) r_ptr_required(b_ptr, "tensor");
    struct ggml_tensor * c = (struct ggml_tensor *) r_ptr_or_null(c_ptr, "freq factors");

    int n_dims = asInteger(n_dims_sexp);
    int mode = asInteger(mode_sexp);
    int n_ctx_orig = asInteger(n_ctx_orig_sexp);
    float freq_base = (float) asReal(freq_base_sexp);
    float freq_scale = (float) asReal(freq_scale_sexp);
    float ext_factor = (float) asReal(ext_factor_sexp);
    float attn_factor = (float) asReal(attn_factor_sexp);
    float beta_fast = (float) asReal(beta_fast_sexp);
    float beta_slow = (float) asReal(beta_slow_sexp);

    int sections[4] = {0, 0, 0, 0};
    if (sections_sexp != R_NilValue && LENGTH(sections_sexp) >= 4) {
        int * sec_ptr = INTEGER(sections_sexp);
        for (int i = 0; i < 4; i++) {
            sections[i] = sec_ptr[i];
        }
    }

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_rope_multi_inplace(ctx, a, b, c, n_dims, sections, mode,
                                                           n_ctx_orig, freq_base, freq_scale,
                                                           ext_factor, attn_factor, beta_fast, beta_slow);

    if (result == NULL) {
        error("Failed to create rope_multi_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Graph Compute with Context
// ============================================================================

// Compute graph using context-based allocation (legacy method)
// Uses ggml_graph_compute() with ggml_cplan
SEXP R_ggml_graph_compute_with_ctx(SEXP ctx_ptr, SEXP graph_ptr, SEXP n_threads_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);

    if (ctx == NULL || graph == NULL) {
        error("Invalid pointer (context or graph is NULL)");
    }

    int n_threads = asInteger(n_threads_sexp);
    if (n_threads <= 0) {
        n_threads = ggmlR_get_n_threads();
    }

    // Create computation plan (threadpool = NULL uses internal threads)
    struct ggml_cplan cplan = ggml_graph_plan(graph, n_threads, NULL);

    // Allocate work buffer if needed
    if (cplan.work_size > 0) {
        cplan.work_data = (uint8_t *) malloc(cplan.work_size);
        if (cplan.work_data == NULL) {
            error("Failed to allocate work buffer (%zu bytes)", cplan.work_size);
        }
    }

    // Compute the graph
    enum ggml_status status = ggml_graph_compute(graph, &cplan);

    // Free work buffer
    if (cplan.work_data != NULL) {
        free(cplan.work_data);
    }

    if (status != GGML_STATUS_SUCCESS) {
        error("Graph computation failed with status: %d", status);
    }

    return R_NilValue;
}

// ============================================================================
// Graph Dump to DOT format
// ============================================================================

// Export graph to DOT format for visualization
SEXP R_ggml_graph_dump_dot(SEXP graph_ptr, SEXP leafs_ptr, SEXP filename_sexp) {
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);
    struct ggml_cgraph * leafs = (leafs_ptr == R_NilValue) ? NULL :
                                  (struct ggml_cgraph *) R_ExternalPtrAddr(leafs_ptr);

    if (graph == NULL) {
        error("Invalid graph pointer");
    }

    const char * filename = CHAR(STRING_ELT(filename_sexp, 0));

    ggml_graph_dump_dot(graph, leafs, filename);

    return R_NilValue;
}

// ============================================================================
// Backend Tensor Data Access
// ============================================================================

// Set tensor data from R vector (works with any backend)
// Element i of an R numeric vector as a float: doubles directly, integers and
// logicals converted here so R does not have to copy the whole vector to double
// first (7 ms per million elements). An integer NA becomes NaN, as a double NA
// does on the way to float.
static inline float r_numeric_float_at(const double * dx, const int * ix, int i) {
    if (dx != NULL) return (float) dx[i];
    return ix[i] == NA_INTEGER ? (float) R_NaN : (float) ix[i];
}

static void r_numeric_ptrs(SEXP x, const double ** dx, const int ** ix) {
    *dx = NULL; *ix = NULL;
    switch (TYPEOF(x)) {
    case REALSXP: *dx = REAL(x);    break;
    case INTSXP:  *ix = INTEGER(x); break;
    case LGLSXP:  *ix = LOGICAL(x); break;
    default: error("tensor data must be numeric, integer or logical");
    }
}

// Index data for an I32 tensor, checked in one pass and returned as int32.
// Rules (and error texts) match the former R-side checks, plus the 1-based
// position of the first offending element:
//   NA / NaN first, then a fractional value, then the int32 range. The range
//   is [-2147483647, 2147483647]: -2147483648 is NA_INTEGER in R, and +-Inf
//   lands here too (trunc(Inf) == Inf, so it is not "fractional").
// INTSXP / LGLSXP are passed through without a copy (NA_LOGICAL ==
// NA_INTEGER). For REALSXP the converted values go to an R_alloc buffer,
// freed by R even when an error longjmps out; the tensor is written only
// after the whole vector has passed.
static const int32_t * r_i32_index_data(SEXP x, R_xlen_t n) {
    R_xlen_t first_na = -1, n_na = 0, first_frac = -1, first_range = -1;
    if (TYPEOF(x) == INTSXP || TYPEOF(x) == LGLSXP) {
        const int * v = INTEGER(x);
        for (R_xlen_t i = 0; i < n; i++) {
            if (v[i] == NA_INTEGER) { if (first_na < 0) first_na = i; n_na++; }
        }
        if (n_na > 0)
            error("index data has %lld NA value(s) (element %lld)",
                  (long long) n_na, (long long) first_na + 1);
        return (const int32_t *) v;
    }
    if (TYPEOF(x) != REALSXP)
        error("index data must be numeric, got %s", type2char(TYPEOF(x)));
    const double * v = REAL(x);
    int32_t * out = (int32_t *) R_alloc((size_t) (n > 0 ? n : 1), sizeof(int32_t));
    for (R_xlen_t i = 0; i < n; i++) {
        double d = v[i];
        if (ISNAN(d)) { if (first_na < 0) first_na = i; n_na++; continue; }
        if (d != trunc(d)) { if (first_frac < 0) first_frac = i; continue; }
        if (d < -2147483647.0 || d > 2147483647.0) {
            if (first_range < 0) first_range = i;
            continue;
        }
        out[i] = (int32_t) d;
    }
    if (n_na > 0)
        error("index data has %lld NA value(s) (element %lld)",
              (long long) n_na, (long long) first_na + 1);
    if (first_frac >= 0)
        error("index data must be whole numbers; found e.g. %.15g (element %lld)",
              v[first_frac], (long long) first_frac + 1);
    if (first_range >= 0)
        error("index data is outside the 32-bit integer range (element %lld)",
              (long long) first_range + 1);
    return out;
}

SEXP R_ggml_backend_tensor_set(SEXP tensor_ptr, SEXP data_sexp, SEXP offset_sexp) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);

    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    // A tensor whose device buffer failed to allocate (out-of-VRAM /
    // fragmentation) reaches here with tensor->buffer == NULL. ggml_backend_tensor_set
    // then dereferences buffer->iface.set_tensor and segfaults at a small address.
    // Surface it as a clean R error instead of crashing the whole R session.
    if (tensor->buffer == NULL) {
        error("Tensor '%s' has no backend buffer (out of device memory or "
              "fragmentation?); cannot set data",
              tensor->name[0] ? tensor->name : "<unnamed>");
    }

    size_t offset = (size_t) asReal(offset_sexp);

    // Determine the data type and size
    if (tensor->type == GGML_TYPE_F32) {
        int n = length(data_sexp);
        size_t size = n * sizeof(float);

        // Convert R doubles (or integers) to float
        const double * dx; const int * ix;
        r_numeric_ptrs(data_sexp, &dx, &ix);
        float * buffer = (float *) malloc(size);
        if (buffer == NULL) {
            error("Failed to allocate buffer");
        }

        for (int i = 0; i < n; i++) {
            buffer[i] = r_numeric_float_at(dx, ix, i);
        }

        ggml_backend_tensor_set(tensor, buffer, offset, size);
        free(buffer);
    } else if (tensor->type == GGML_TYPE_I32) {
        R_xlen_t n = XLENGTH(data_sexp);
        const int32_t * vals = r_i32_index_data(data_sexp, n);
        if (n > 0)
            ggml_backend_tensor_set(tensor, vals, offset, (size_t) n * sizeof(int32_t));
    } else if (tensor->type == GGML_TYPE_F16) {
        int n = length(data_sexp);
        size_t size = n * sizeof(ggml_fp16_t);

        const double * dx; const int * ix;
        r_numeric_ptrs(data_sexp, &dx, &ix);
        ggml_fp16_t * buffer = (ggml_fp16_t *) malloc(size);
        if (buffer == NULL) {
            error("Failed to allocate buffer");
        }

        for (int i = 0; i < n; i++) {
            buffer[i] = ggml_fp32_to_fp16(r_numeric_float_at(dx, ix, i));
        }

        ggml_backend_tensor_set(tensor, buffer, offset, size);
        free(buffer);
    } else if (tensor->type == GGML_TYPE_BF16) {
        int n = length(data_sexp);
        size_t size = n * sizeof(ggml_bf16_t);

        ggml_bf16_t * buffer = (ggml_bf16_t *) malloc(size);
        if (buffer == NULL) {
            error("Failed to allocate buffer");
        }

        double * r_data = REAL(data_sexp);
        float * tmp = (float *) malloc(n * sizeof(float));
        if (tmp == NULL) { free(buffer); error("Failed to allocate tmp buffer"); }
        for (int i = 0; i < n; i++) tmp[i] = (float) r_data[i];
        ggml_fp32_to_bf16_row(tmp, buffer, (int64_t) n);
        free(tmp);

        ggml_backend_tensor_set(tensor, buffer, offset, size);
        free(buffer);
    } else if (tensor->type == GGML_TYPE_F64 && TYPEOF(data_sexp) == REALSXP) {
        int n = length(data_sexp);
        ggml_backend_tensor_set(tensor, REAL(data_sexp), offset, n * sizeof(double));
    } else if (tensor->type == GGML_TYPE_F64 || tensor->type == GGML_TYPE_I64) {
        // F64 from integer/logical, and I64 from any numeric. Range and
        // whole-number checks for I64 are done in R (nn_tensor_values);
        // values here are exact integers within +-2^53.
        int n = length(data_sexp);
        const double * dx; const int * ix;
        r_numeric_ptrs(data_sexp, &dx, &ix);
        void * buffer = malloc(n * sizeof(int64_t));   // == sizeof(double)
        if (buffer == NULL) {
            error("Failed to allocate buffer");
        }
        if (tensor->type == GGML_TYPE_F64) {
            double * b = (double *) buffer;
            for (int i = 0; i < n; i++) {
                b[i] = dx != NULL ? dx[i] : (ix[i] == NA_INTEGER ? R_NaN : (double) ix[i]);
            }
        } else {
            int64_t * b = (int64_t *) buffer;
            for (int i = 0; i < n; i++) {
                b[i] = dx != NULL ? (int64_t) dx[i] : (int64_t) ix[i];
            }
        }
        ggml_backend_tensor_set(tensor, buffer, offset, n * sizeof(int64_t));
        free(buffer);
    } else if (TYPEOF(data_sexp) == RAWSXP) {
        // Raw bytes — pass through directly (for quantized types: Q4_K, Q8_0, etc.)
        size_t size = (size_t) length(data_sexp);
        ggml_backend_tensor_set(tensor, RAW(data_sexp), offset, size);
    } else {
        error("Unsupported tensor type for ggml_backend_tensor_set");
    }

    return R_NilValue;
}

// Get tensor data to R vector (works with any backend)
SEXP R_ggml_backend_tensor_get(SEXP tensor_ptr, SEXP offset_sexp, SEXP size_sexp) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) r_ptr_required(tensor_ptr, "tensor");

    // See R_ggml_backend_tensor_set: a tensor with no device buffer would
    // segfault inside ggml_backend_tensor_get. Fail cleanly instead.
    if (tensor->buffer == NULL) {
        error("Tensor '%s' has no backend buffer (out of device memory or "
              "fragmentation?); cannot get data",
              tensor->name[0] ? tensor->name : "<unnamed>");
    }

    size_t offset = (size_t) asReal(offset_sexp);
    int64_t n_elements = (size_sexp == R_NilValue) ?
                         ggml_nelements(tensor) : (int64_t) asReal(size_sexp);

    if (tensor->type == GGML_TYPE_F32) {
        size_t size = n_elements * sizeof(float);

        float * buffer = (float *) malloc(size);
        if (buffer == NULL) {
            error("Failed to allocate buffer");
        }

        ggml_backend_tensor_get(tensor, buffer, offset, size);

        SEXP result = PROTECT(allocVector(REALSXP, n_elements));
        double * r_data = REAL(result);
        for (int64_t i = 0; i < n_elements; i++) {
            r_data[i] = (double) buffer[i];
        }

        free(buffer);
        UNPROTECT(1);
        return result;
    } else if (tensor->type == GGML_TYPE_I32) {
        size_t size = n_elements * sizeof(int32_t);

        SEXP result = PROTECT(allocVector(INTSXP, n_elements));
        ggml_backend_tensor_get(tensor, INTEGER(result), offset, size);

        UNPROTECT(1);
        return result;
    } else if (tensor->type == GGML_TYPE_F16) {
        size_t size = n_elements * sizeof(ggml_fp16_t);

        ggml_fp16_t * buffer = (ggml_fp16_t *) malloc(size);
        if (buffer == NULL) {
            error("Failed to allocate buffer");
        }

        ggml_backend_tensor_get(tensor, buffer, offset, size);

        SEXP result = PROTECT(allocVector(REALSXP, n_elements));
        double * r_data = REAL(result);
        for (int64_t i = 0; i < n_elements; i++) {
            r_data[i] = (double) ggml_fp16_to_fp32(buffer[i]);
        }

        free(buffer);
        UNPROTECT(1);
        return result;
    } else if (tensor->type == GGML_TYPE_BF16) {
        size_t size = n_elements * sizeof(ggml_bf16_t);

        ggml_bf16_t * buffer = (ggml_bf16_t *) malloc(size);
        if (buffer == NULL) {
            error("Failed to allocate buffer");
        }

        ggml_backend_tensor_get(tensor, buffer, offset, size);

        float * tmp = (float *) malloc(n_elements * sizeof(float));
        if (tmp == NULL) { free(buffer); error("Failed to allocate tmp buffer"); }
        ggml_bf16_to_fp32_row(buffer, tmp, (int64_t) n_elements);
        free(buffer);

        SEXP result = PROTECT(allocVector(REALSXP, n_elements));
        double * r_data = REAL(result);
        for (int64_t i = 0; i < n_elements; i++) {
            r_data[i] = (double) tmp[i];
        }

        free(tmp);
        UNPROTECT(1);
        return result;
    } else if (tensor->type == GGML_TYPE_F64) {
        SEXP result = PROTECT(allocVector(REALSXP, n_elements));
        ggml_backend_tensor_get(tensor, REAL(result), offset, n_elements * sizeof(double));
        UNPROTECT(1);
        return result;
    } else if (tensor->type == GGML_TYPE_I64) {
        // R has no int64: returned as double, exact for |v| <= 2^53
        SEXP result = PROTECT(allocVector(REALSXP, n_elements));
        double * r_data = REAL(result);
        int64_t * buffer = (int64_t *) malloc(n_elements * sizeof(int64_t));
        if (buffer == NULL) {
            error("Failed to allocate buffer");
        }
        ggml_backend_tensor_get(tensor, buffer, offset, n_elements * sizeof(int64_t));

        const int64_t exact = (int64_t) 1 << 53;
        int64_t n_inexact = 0;
        for (int64_t i = 0; i < n_elements; i++) {
            if (buffer[i] > exact || buffer[i] < -exact) n_inexact++;
            r_data[i] = (double) buffer[i];
        }
        free(buffer);
        if (n_inexact > 0) {
            warning("%lld I64 value(s) exceed 2^53 in magnitude and lose precision as double",
                    (long long) n_inexact);
        }
        UNPROTECT(1);
        return result;
    } else {
        error("Unsupported tensor type for ggml_backend_tensor_get");
        return R_NilValue;
    }
}

// ============================================================================
// Backend Context Tensor Allocation
// ============================================================================

// Finalizer: free the backend buffer when its external pointer is GC'd.
// Cleared on manual R_ggml_backend_buffer_free, so this never double-frees.
static void r_ggml_backend_buffer_finalizer(SEXP ptr) {
    ggml_backend_buffer_t buffer = (ggml_backend_buffer_t) R_ExternalPtrAddr(ptr);
    if (buffer != NULL) {
        ggml_backend_buffer_free(buffer);
        R_ClearExternalPtr(ptr);
    }
}

// Allocate all tensors in a context using a backend
SEXP R_ggml_backend_alloc_ctx_tensors(SEXP ctx_ptr, SEXP backend_ptr) {
    // r_ptr_required() rather than R_ExternalPtrAddr(): callers reach here with
    // a plain R NULL when no backend was ever created -- ag_device("cpu")
    // leaves .ag_device_state$backend unset, for one. R_ExternalPtrAddr() on a
    // NILSXP does not return NULL; it reads a field off an object that is not
    // an external pointer at all, producing a garbage address that passes a
    // != NULL check and then segfaults inside ggml-alloc.
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    ggml_backend_t backend = (ggml_backend_t) r_ptr_required(backend_ptr, "backend");

    // ggml-alloc returns NULL for two different outcomes: a real allocation
    // failure, and "every tensor already has memory" (ggml-alloc.c:1214-1220,
    // which also covers an empty context). Only the first is an error, so
    // decide which one this is BEFORE calling.
    //
    // The test must match the upstream criterion for "needs allocating"
    // exactly (ggml-alloc.c:1185): a tensor is skipped when it is a view
    // (view_src != NULL, it borrows its parent's memory) OR when data is
    // already set for any other reason (e.g. created in a no_alloc = false
    // context). Anything else contributes to the buffer size.
    bool needs_alloc = false;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx);
         t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (t->data == NULL && t->view_src == NULL) {
            needs_alloc = true;
            break;
        }
    }

    if (!needs_alloc) {
        return R_NilValue;
    }

    // Register the owner before allocation. The tag keeps the backend alive.
    SEXP ptr = PROTECT(R_MakeExternalPtr(NULL, backend_ptr, R_NilValue));
    R_RegisterCFinalizerEx(ptr, r_ggml_backend_buffer_finalizer, TRUE);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    R_SetExternalPtrAddr(ptr, buffer);

    if (buffer == NULL) {
        error("Failed to allocate context tensors (out of device memory?)");
    }

    // ggml-alloc can return a non-NULL buffer yet leave a tensor without a
    // backend buffer if a later sub-allocation ran out of device memory. That
    // tensor then has no device buffer, and the only downstream signal is a raw
    // GGML_ASSERT(buffer != nullptr) deep in the Vulkan backend at compute time.
    // Surface it here as a clean R error instead.
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx);
         t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src == NULL && t->buffer == NULL) {
            error("Failed to allocate device buffer for tensor '%s' "
                  "(out of device memory or fragmentation?)",
                  t->name[0] ? t->name : "<unnamed>");
        }
    }

    // Anchor the buffer to the context that owns the tensors living inside it.
    //
    // The tensors allocated above point into this buffer but hold no R-level
    // reference to it, so a caller who discards the return value -- e.g. a bare
    // `ggml_backend_alloc_ctx_tensors(ctx, backend)` -- leaves the external
    // pointer unreachable. The next GC then runs the finalizer and frees device
    // memory while the tensors are still in use, and the first
    // ggml_backend_tensor_set/get segfaults. Storing the buffer in the context's
    // protected slot makes it reachable for as long as the context is, so the
    // buffer cannot outlive its tensors' owner regardless of what the caller
    // does with the result.
    //
    // A context may be allocated more than once (successive backends, or a
    // second call after ggml_set_no_alloc); chain the previous entry onto a list
    // so no earlier buffer is dropped from the protection graph.
    SEXP prev = R_ExternalPtrProtected(ctx_ptr);
    if (prev == R_NilValue) {
        R_SetExternalPtrProtected(ctx_ptr, ptr);
    } else {
        SEXP chain = PROTECT(CONS(ptr, prev));
        R_SetExternalPtrProtected(ctx_ptr, chain);
        UNPROTECT(1);
    }

    UNPROTECT(1);
    return ptr;
}

// ============================================================================
// Graph Allocator (gallocr)
// ============================================================================

// Create a new graph allocator with CPU buffer type
SEXP R_ggml_gallocr_new(void) {
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
    ggml_gallocr_t galloc = ggml_gallocr_new(buft);

    if (galloc == NULL) {
        error("Failed to create graph allocator");
    }

    return R_MakeExternalPtr(galloc, R_NilValue, R_NilValue);
}

// Create graph allocator with specific buffer type
SEXP R_ggml_gallocr_new_buft(SEXP buft_ptr) {
    ggml_backend_buffer_type_t buft = (buft_ptr == R_NilValue) ?
        ggml_backend_cpu_buffer_type() :
        (ggml_backend_buffer_type_t) R_ExternalPtrAddr(buft_ptr);

    ggml_gallocr_t galloc = ggml_gallocr_new(buft);

    if (galloc == NULL) {
        error("Failed to create graph allocator");
    }

    return R_MakeExternalPtr(galloc, R_NilValue, R_NilValue);
}

// Free graph allocator
SEXP R_ggml_gallocr_free(SEXP galloc_ptr) {
    ggml_gallocr_t galloc = (ggml_gallocr_t) r_ptr_freeable(galloc_ptr, "graph allocator");

    if (galloc != NULL) {
        ggml_gallocr_free(galloc);
        R_ClearExternalPtr(galloc_ptr);
    }

    return R_NilValue;
}

// Reserve memory for a graph (optional, for pre-allocation)
SEXP R_ggml_gallocr_reserve(SEXP galloc_ptr, SEXP graph_ptr) {
    ggml_gallocr_t galloc = (ggml_gallocr_t) R_ExternalPtrAddr(galloc_ptr);
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);

    if (galloc == NULL || graph == NULL) {
        error("Invalid pointer");
    }

    bool success = ggml_gallocr_reserve(galloc, graph);

    return ScalarLogical(success);
}

// Allocate memory for a graph
SEXP R_ggml_gallocr_alloc_graph(SEXP galloc_ptr, SEXP graph_ptr) {
    ggml_gallocr_t galloc = (ggml_gallocr_t) R_ExternalPtrAddr(galloc_ptr);
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);

    if (galloc == NULL || graph == NULL) {
        error("Invalid pointer");
    }

    bool success = ggml_gallocr_alloc_graph(galloc, graph);

    return ScalarLogical(success);
}

// Get buffer size used by the allocator
SEXP R_ggml_gallocr_get_buffer_size(SEXP galloc_ptr, SEXP buffer_id_sexp) {
    ggml_gallocr_t galloc = (ggml_gallocr_t) R_ExternalPtrAddr(galloc_ptr);

    if (galloc == NULL) {
        error("Invalid galloc pointer");
    }

    int buffer_id = asInteger(buffer_id_sexp);
    size_t size = ggml_gallocr_get_buffer_size(galloc, buffer_id);

    return ScalarReal((double) size);
}

// ============================================================================
// Backend Buffer Operations
// ============================================================================

// Free a backend buffer
SEXP R_ggml_backend_buffer_free(SEXP buffer_ptr) {
    ggml_backend_buffer_t buffer = (ggml_backend_buffer_t) r_ptr_freeable(buffer_ptr, "buffer");

    if (buffer != NULL) {
        ggml_backend_buffer_free(buffer);
        R_ClearExternalPtr(buffer_ptr);
    }

    return R_NilValue;
}

// Get buffer size
SEXP R_ggml_backend_buffer_get_size(SEXP buffer_ptr) {
    ggml_backend_buffer_t buffer = (ggml_backend_buffer_t) R_ExternalPtrAddr(buffer_ptr);

    if (buffer == NULL) {
        error("Invalid buffer pointer");
    }

    size_t size = ggml_backend_buffer_get_size(buffer);
    return ScalarReal((double) size);
}

// Get buffer name
SEXP R_ggml_backend_buffer_name(SEXP buffer_ptr) {
    ggml_backend_buffer_t buffer = (ggml_backend_buffer_t) R_ExternalPtrAddr(buffer_ptr);

    if (buffer == NULL) {
        error("Invalid buffer pointer");
    }

    const char * name = ggml_backend_buffer_name(buffer);
    return mkString(name);
}

// ============================================================================
// Scalar Tensor Creation
// ============================================================================

// Create a scalar i32 tensor
SEXP R_ggml_new_i32(SEXP ctx_ptr, SEXP value_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    if (ctx == NULL) {
        error("Invalid context pointer");
    }

    int32_t value = (int32_t) asInteger(value_sexp);
    struct ggml_tensor * tensor = ggml_new_i32(ctx, value);

    if (tensor == NULL) {
        error("Failed to create i32 scalar tensor");
    }

    return R_MakeExternalPtr(tensor, R_NilValue, R_NilValue);
}

// Create a scalar f32 tensor
SEXP R_ggml_new_f32(SEXP ctx_ptr, SEXP value_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    if (ctx == NULL) {
        error("Invalid context pointer");
    }

    float value = (float) asReal(value_sexp);
    struct ggml_tensor * tensor = ggml_new_f32(ctx, value);

    if (tensor == NULL) {
        error("Failed to create f32 scalar tensor");
    }

    return R_MakeExternalPtr(tensor, R_NilValue, R_NilValue);
}

// ============================================================================
// View Operations with Offset
// ============================================================================

// 1D view with byte offset
SEXP R_ggml_view_1d(SEXP ctx_ptr, SEXP a_ptr, SEXP ne0_sexp, SEXP offset_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int64_t ne0 = (int64_t) asReal(ne0_sexp);
    size_t offset = (size_t) asReal(offset_sexp);

    struct ggml_tensor * result = ggml_view_1d(ctx, a, ne0, offset);

    if (result == NULL) {
        error("Failed to create view_1d");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// 2D view with byte offset
SEXP R_ggml_view_2d(SEXP ctx_ptr, SEXP a_ptr, SEXP ne0_sexp, SEXP ne1_sexp,
                    SEXP nb1_sexp, SEXP offset_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int64_t ne0 = (int64_t) asReal(ne0_sexp);
    int64_t ne1 = (int64_t) asReal(ne1_sexp);
    size_t nb1 = (size_t) asReal(nb1_sexp);
    size_t offset = (size_t) asReal(offset_sexp);

    struct ggml_tensor * result = ggml_view_2d(ctx, a, ne0, ne1, nb1, offset);

    if (result == NULL) {
        error("Failed to create view_2d");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// 3D view with byte offset
SEXP R_ggml_view_3d(SEXP ctx_ptr, SEXP a_ptr, SEXP ne0_sexp, SEXP ne1_sexp, SEXP ne2_sexp,
                    SEXP nb1_sexp, SEXP nb2_sexp, SEXP offset_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int64_t ne0 = (int64_t) asReal(ne0_sexp);
    int64_t ne1 = (int64_t) asReal(ne1_sexp);
    int64_t ne2 = (int64_t) asReal(ne2_sexp);
    size_t nb1 = (size_t) asReal(nb1_sexp);
    size_t nb2 = (size_t) asReal(nb2_sexp);
    size_t offset = (size_t) asReal(offset_sexp);

    struct ggml_tensor * result = ggml_view_3d(ctx, a, ne0, ne1, ne2, nb1, nb2, offset);

    if (result == NULL) {
        error("Failed to create view_3d");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// 4D view with byte offset
SEXP R_ggml_view_4d(SEXP ctx_ptr, SEXP a_ptr, SEXP ne0_sexp, SEXP ne1_sexp,
                    SEXP ne2_sexp, SEXP ne3_sexp,
                    SEXP nb1_sexp, SEXP nb2_sexp, SEXP nb3_sexp, SEXP offset_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int64_t ne0 = (int64_t) asReal(ne0_sexp);
    int64_t ne1 = (int64_t) asReal(ne1_sexp);
    int64_t ne2 = (int64_t) asReal(ne2_sexp);
    int64_t ne3 = (int64_t) asReal(ne3_sexp);
    size_t nb1 = (size_t) asReal(nb1_sexp);
    size_t nb2 = (size_t) asReal(nb2_sexp);
    size_t nb3 = (size_t) asReal(nb3_sexp);
    size_t offset = (size_t) asReal(offset_sexp);

    struct ggml_tensor * result = ggml_view_4d(ctx, a, ne0, ne1, ne2, ne3, nb1, nb2, nb3, offset);

    if (result == NULL) {
        error("Failed to create view_4d");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_view_5d(SEXP ctx_ptr, SEXP a_ptr, SEXP ne0_sexp, SEXP ne1_sexp,
                    SEXP ne2_sexp, SEXP ne3_sexp, SEXP ne4_sexp,
                    SEXP nb1_sexp, SEXP nb2_sexp, SEXP nb3_sexp, SEXP nb4_sexp,
                    SEXP offset_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int64_t ne0 = (int64_t) asReal(ne0_sexp);
    int64_t ne1 = (int64_t) asReal(ne1_sexp);
    int64_t ne2 = (int64_t) asReal(ne2_sexp);
    int64_t ne3 = (int64_t) asReal(ne3_sexp);
    int64_t ne4 = (int64_t) asReal(ne4_sexp);
    size_t nb1 = (size_t) asReal(nb1_sexp);
    size_t nb2 = (size_t) asReal(nb2_sexp);
    size_t nb3 = (size_t) asReal(nb3_sexp);
    size_t nb4 = (size_t) asReal(nb4_sexp);
    size_t offset = (size_t) asReal(offset_sexp);

    if (ne0 < 1 || ne1 < 1 || ne2 < 1 || ne3 < 1 || ne4 < 1) {
        error("view_5d: every ne must be >= 1");
    }
    // last byte the view touches must lie inside the source tensor
    // (rows of a quantized type are whole blocks; ggml_row_size covers both)
    const size_t last = offset + ggml_row_size(a->type, ne0) + (size_t)(ne1 - 1) * nb1 +
                        (size_t)(ne2 - 1) * nb2 + (size_t)(ne3 - 1) * nb3 +
                        (size_t)(ne4 - 1) * nb4;
    if (last > ggml_nbytes(a)) {
        error("view_5d: view spans %zu bytes, source tensor has %zu", last, ggml_nbytes(a));
    }

    struct ggml_tensor * result = ggml_view_5d(ctx, a, ne0, ne1, ne2, ne3, ne4,
                                               nb1, nb2, nb3, nb4, offset);

    if (result == NULL) {
        error("Failed to create view_5d");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Copy Operation
// ============================================================================

// Copy tensor a to tensor b (with type conversion if needed)
SEXP R_ggml_cpy(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_cpy(ctx, a, b);

    if (result == NULL) {
        error("Failed to create cpy operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Cast a tensor to another type (bitwise copy semantics, GGML_OP_CPY)
SEXP R_ggml_cast(SEXP ctx_ptr, SEXP a_ptr, SEXP type) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_cast(ctx, a, (enum ggml_type) asInteger(type));

    if (result == NULL) {
        error("Failed to create cast operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Numeric type conversion (truncate/round rather than reinterpret)
SEXP R_ggml_cast_numeric(SEXP ctx_ptr, SEXP a_ptr, SEXP type) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_cast_numeric(ctx, a, (enum ggml_type) asInteger(type));

    if (result == NULL) {
        error("Failed to create cast_numeric operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Set Operation
// ============================================================================

// Set a[offset:] = b (copy b into a starting at offset)
SEXP R_ggml_set(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr,
                SEXP nb1_sexp, SEXP nb2_sexp, SEXP nb3_sexp, SEXP offset_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    size_t nb1 = (size_t) asReal(nb1_sexp);
    size_t nb2 = (size_t) asReal(nb2_sexp);
    size_t nb3 = (size_t) asReal(nb3_sexp);
    size_t offset = (size_t) asReal(offset_sexp);

    struct ggml_tensor * result = ggml_set(ctx, a, b, nb1, nb2, nb3, offset);

    if (result == NULL) {
        error("Failed to create set operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// 1D set - simpler interface
SEXP R_ggml_set_1d(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP offset_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    size_t offset = (size_t) asReal(offset_sexp);
    struct ggml_tensor * result = ggml_set_1d(ctx, a, b, offset);

    if (result == NULL) {
        error("Failed to create set_1d operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// 2D set
SEXP R_ggml_set_2d(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP nb1_sexp, SEXP offset_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    size_t nb1 = (size_t) asReal(nb1_sexp);
    size_t offset = (size_t) asReal(offset_sexp);
    struct ggml_tensor * result = ggml_set_2d(ctx, a, b, nb1, offset);

    if (result == NULL) {
        error("Failed to create set_2d operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Matrix Operations
// ============================================================================

// Outer product: C = a * b^T
SEXP R_ggml_out_prod(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_out_prod(ctx, a, b);

    if (result == NULL) {
        error("Failed to create out_prod operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ggmlR extension: out_prod with the row sums of a as one more column.
// The constructor's asserts are checked here first, so a bad call is an R
// error rather than an abort.
SEXP R_ggml_out_prod_rowsum(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }
    /* b may be F16 (the f16 graph backward's forward snapshot): the Vulkan
     * kernel reads it as float. The CPU kernel takes F32 only. */
    if (a->type != GGML_TYPE_F32 ||
        (b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_F16)) {
        error("ggml_out_prod_rowsum: a must be F32, b F32 or F16");
    }
    if (a->ne[1] != b->ne[1] || b->ne[2] % a->ne[2] != 0 || b->ne[3] % a->ne[3] != 0) {
        error("ggml_out_prod_rowsum: a and b must share ne[1], and b's ne[2], ne[3] "
              "must be multiples of a's");
    }
    if (a->ne[4] != 1 || b->ne[4] != 1) {
        error("ggml_out_prod_rowsum: 4D at most (ne[4] must be 1)");
    }
    if (ggml_is_transposed(a)) {
        error("ggml_out_prod_rowsum: a must not be transposed");
    }

    struct ggml_tensor * result = ggml_out_prod_rowsum(ctx, a, b);
    if (result == NULL) {
        error("Failed to create out_prod_rowsum operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Diagonal matrix from vector
SEXP R_ggml_diag(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_diag(ctx, a);

    if (result == NULL) {
        error("Failed to create diag operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Backward Pass Operations (for training)
// ============================================================================

// SiLU backward
SEXP R_ggml_silu_back(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_silu_back(ctx, a, b);

    if (result == NULL) {
        error("Failed to create silu_back operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_gelu_back(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_gelu_back(ctx, a, b);

    if (result == NULL) {
        error("Failed to create gelu_back operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Get rows backward
SEXP R_ggml_get_rows_back(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP c_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    struct ggml_tensor * c = (struct ggml_tensor *) R_ExternalPtrAddr(c_ptr);

    if (ctx == NULL || a == NULL || b == NULL || c == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_get_rows_back(ctx, a, b, c);

    if (result == NULL) {
        error("Failed to create get_rows_back operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Softmax backward (extended version)
SEXP R_ggml_soft_max_ext_back(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr,
                               SEXP scale_sexp, SEXP max_bias_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    float scale = (float) asReal(scale_sexp);
    float max_bias = (float) asReal(max_bias_sexp);

    struct ggml_tensor * result = ggml_soft_max_ext_back(ctx, a, b, scale, max_bias);

    if (result == NULL) {
        error("Failed to create soft_max_ext_back operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Softmax backward inplace (extended version)
SEXP R_ggml_soft_max_ext_back_inplace(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr,
                                       SEXP scale_sexp, SEXP max_bias_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    float scale = (float) asReal(scale_sexp);
    float max_bias = (float) asReal(max_bias_sexp);

    struct ggml_tensor * result = ggml_soft_max_ext_back_inplace(ctx, a, b, scale, max_bias);

    if (result == NULL) {
        error("Failed to create soft_max_ext_back_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// RoPE backward (extended version)
SEXP R_ggml_rope_ext_back(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP c_ptr,
                          SEXP n_dims_sexp, SEXP mode_sexp, SEXP n_ctx_orig_sexp,
                          SEXP freq_base_sexp, SEXP freq_scale_sexp,
                          SEXP ext_factor_sexp, SEXP attn_factor_sexp,
                          SEXP beta_fast_sexp, SEXP beta_slow_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * a = (struct ggml_tensor *) r_ptr_required(a_ptr, "tensor");
    struct ggml_tensor * b = (struct ggml_tensor *) r_ptr_required(b_ptr, "tensor");
    struct ggml_tensor * c = (struct ggml_tensor *) r_ptr_or_null(c_ptr, "freq factors");

    int n_dims = asInteger(n_dims_sexp);
    int mode = asInteger(mode_sexp);
    int n_ctx_orig = asInteger(n_ctx_orig_sexp);
    float freq_base = (float) asReal(freq_base_sexp);
    float freq_scale = (float) asReal(freq_scale_sexp);
    float ext_factor = (float) asReal(ext_factor_sexp);
    float attn_factor = (float) asReal(attn_factor_sexp);
    float beta_fast = (float) asReal(beta_fast_sexp);
    float beta_slow = (float) asReal(beta_slow_sexp);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_rope_ext_back(ctx, a, b, c, n_dims, mode, n_ctx_orig,
                                                       freq_base, freq_scale, ext_factor,
                                                       attn_factor, beta_fast, beta_slow);

    if (result == NULL) {
        error("Failed to create rope_ext_back operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Concatenation
// ============================================================================

// Concatenate tensors along specified dimension
SEXP R_ggml_concat(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP dim_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    int dim = asInteger(dim_sexp);
    struct ggml_tensor * result = ggml_concat(ctx, a, b, dim);

    if (result == NULL) {
        error("Failed to create concat operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Mixture of Experts (MoE) Operations
// ============================================================================

// Indirect matrix multiplication for MoE
// as: stacked expert weight matrices [n_embd, n_ff, n_experts]
// b: input tensor
// ids: expert selection indices
SEXP R_ggml_mul_mat_id(SEXP ctx_ptr, SEXP as_ptr, SEXP b_ptr, SEXP ids_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * as = (struct ggml_tensor *) R_ExternalPtrAddr(as_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    struct ggml_tensor * ids = (struct ggml_tensor *) R_ExternalPtrAddr(ids_ptr);

    if (ctx == NULL || as == NULL || b == NULL || ids == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_mul_mat_id(ctx, as, b, ids);

    if (result == NULL) {
        error("Failed to create mul_mat_id operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Flash Attention
// ============================================================================

// Flash Attention with KV cache support
// q: query tensor  [n_embd, n_head, n_tokens, batch]
// k: key tensor    [n_embd, n_head_kv, n_kv, batch]
// v: value tensor  [n_embd, n_head_kv, n_kv, batch]
// mask: attention mask (optional, can be NULL)
// scale: attention scale (usually 1/sqrt(head_dim))
// max_bias: maximum ALiBi bias (0 = disabled)
// logit_softcap: softcap for logits (0 = disabled)
SEXP R_ggml_flash_attn_ext(SEXP ctx_ptr, SEXP q_ptr, SEXP k_ptr, SEXP v_ptr,
                           SEXP mask_ptr, SEXP scale_sexp, SEXP max_bias_sexp,
                           SEXP logit_softcap_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * q = (struct ggml_tensor *) r_ptr_required(q_ptr, "tensor");
    struct ggml_tensor * k = (struct ggml_tensor *) r_ptr_required(k_ptr, "tensor");
    struct ggml_tensor * v = (struct ggml_tensor *) r_ptr_required(v_ptr, "tensor");
    struct ggml_tensor * mask = (struct ggml_tensor *) r_ptr_or_null(mask_ptr, "mask");
    float scale = (float) asReal(scale_sexp);
    float max_bias = (float) asReal(max_bias_sexp);
    float logit_softcap = (float) asReal(logit_softcap_sexp);

    if (ctx == NULL || q == NULL || k == NULL || v == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_flash_attn_ext(ctx, q, k, v, mask,
                                                       scale, max_bias, logit_softcap);

    if (result == NULL) {
        error("Failed to create flash_attn_ext operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Flash Attention backward pass (for training)
// q, k, v: same as forward pass
// d: gradient from upstream (same shape as output)
// masked: whether causal mask was used
SEXP R_ggml_flash_attn_back(SEXP ctx_ptr, SEXP q_ptr, SEXP k_ptr, SEXP v_ptr,
                            SEXP mask_ptr, SEXP d_ptr, SEXP scale_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * q = (struct ggml_tensor *) r_ptr_required(q_ptr, "tensor");
    struct ggml_tensor * k = (struct ggml_tensor *) r_ptr_required(k_ptr, "tensor");
    struct ggml_tensor * v = (struct ggml_tensor *) r_ptr_required(v_ptr, "tensor");
    struct ggml_tensor * mask = (struct ggml_tensor *) r_ptr_or_null(mask_ptr, "mask");
    struct ggml_tensor * d = (struct ggml_tensor *) r_ptr_required(d_ptr, "tensor");
    float scale = (float) Rf_asReal(scale_sexp);

    struct ggml_tensor * result = ggml_flash_attn_back(ctx, q, k, v, mask, d, scale);

    if (result == NULL) {
        Rf_error("Failed to create flash_attn_back operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Sequence/Token Operations
// ============================================================================

// Pad tensor with zeros
// p0, p1, p2, p3: padding amounts for each dimension (right side only)
SEXP R_ggml_pad(SEXP ctx_ptr, SEXP a_ptr, SEXP p0_sexp, SEXP p1_sexp,
                SEXP p2_sexp, SEXP p3_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int p0 = asInteger(p0_sexp);
    int p1 = asInteger(p1_sexp);
    int p2 = asInteger(p2_sexp);
    int p3 = asInteger(p3_sexp);

    struct ggml_tensor * result = ggml_pad(ctx, a, p0, p1, p2, p3);

    if (result == NULL) {
        error("Failed to create pad operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Pad with zeros on both sides of each dimension: lp before, rp after.
SEXP R_ggml_pad_ext(SEXP ctx_ptr, SEXP a_ptr, SEXP lp_sexp, SEXP rp_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }
    if (length(lp_sexp) != 4 || length(rp_sexp) != 4) {
        error("lp and rp must have length 4");
    }
    int * lp = INTEGER(lp_sexp);
    int * rp = INTEGER(rp_sexp);
    for (int i = 0; i < 4; i++) {
        if (lp[i] < 0 || rp[i] < 0) error("padding must be non-negative");
    }

    struct ggml_tensor * result = ggml_pad_ext(ctx, a, lp[0], rp[0], lp[1], rp[1],
                                               lp[2], rp[2], lp[3], rp[3]);
    if (result == NULL) {
        error("Failed to create pad_ext operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Argsort - returns indices that would sort the tensor
// order: 0 = ascending (GGML_SORT_ORDER_ASC), 1 = descending (GGML_SORT_ORDER_DESC)
SEXP R_ggml_argsort(SEXP ctx_ptr, SEXP a_ptr, SEXP order_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int order_int = asInteger(order_sexp);
    enum ggml_sort_order order = (order_int == 0) ? GGML_SORT_ORDER_ASC : GGML_SORT_ORDER_DESC;

    struct ggml_tensor * result = ggml_argsort(ctx, a, order);

    if (result == NULL) {
        error("Failed to create argsort operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Top-K - returns top k elements per row
// Note: the resulting indices are in no particular order
SEXP R_ggml_top_k(SEXP ctx_ptr, SEXP a_ptr, SEXP k_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int k = asInteger(k_sexp);

    struct ggml_tensor * result = ggml_top_k(ctx, a, k);

    if (result == NULL) {
        error("Failed to create top_k operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Sequence Operations - Additional
// ============================================================================

// Repeat backward - sums repetitions back to original shape
SEXP R_ggml_repeat_back(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_repeat_back(ctx, a, b);

    if (result == NULL) {
        error("Failed to create repeat_back operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Upscale - multiply ne0 and ne1 by scale factor
// mode: 0 = nearest, 1 = bilinear, 2 = bicubic
SEXP R_ggml_upscale(SEXP ctx_ptr, SEXP a_ptr, SEXP scale_factor_sexp, SEXP mode_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int scale_factor = asInteger(scale_factor_sexp);
    int mode_int = asInteger(mode_sexp);
    enum ggml_scale_mode mode = (enum ggml_scale_mode) mode_int;

    struct ggml_tensor * result = ggml_upscale(ctx, a, scale_factor, mode);

    if (result == NULL) {
        error("Failed to create upscale operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Utility Functions - Additional
// ============================================================================

// Get type size in bytes
SEXP R_ggml_type_size(SEXP type_sexp) {
    enum ggml_type type = (enum ggml_type) asInteger(type_sexp);
    size_t size = ggml_type_size(type);
    return ScalarReal((double) size);
}

// Get element size for tensor
SEXP R_ggml_element_size(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    size_t size = ggml_element_size(tensor);
    return ScalarReal((double) size);
}

// Get number of rows
SEXP R_ggml_nrows(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    int64_t nrows = ggml_nrows(tensor);
    return ScalarReal((double) nrows);
}

// Compare tensor shapes
SEXP R_ggml_are_same_shape(SEXP a_ptr, SEXP b_ptr) {
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (a == NULL || b == NULL) {
        error("Invalid tensor pointer");
    }

    bool same = ggml_are_same_shape(a, b);
    return ScalarLogical(same);
}

// Set tensor name
SEXP R_ggml_set_name(SEXP tensor_ptr, SEXP name_sexp) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    const char * name = CHAR(STRING_ELT(name_sexp, 0));
    ggml_set_name(tensor, name);

    return tensor_ptr;  // Return the tensor for chaining
}

// Set tensor as trainable parameter (for backpropagation)
SEXP R_ggml_set_param(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    ggml_set_param(tensor);

    return tensor_ptr;
}

// Leaf alias of an already COMPUTED tensor: same memory, op NONE, no src[].
//
// Putting a computed node straight into a new graph is not "reading its value":
// ggml_build_forward_expand() walks src[] and adds every ancestor with an op as
// a node to compute, so the whole chain is re-run from the leaves' CURRENT
// values. Measured: a per-op Adam step copied b's gradient through such a graph
// after W's step had moved W, and got b's gradient for the NEW W (-9%).
//
// ggml_view_tensor() gives exactly a leaf over the same bytes: op stays NONE,
// src[] stays empty, nb is copied, and a view of a view is collapsed to the
// root buffer (view_offs accumulated, ggml-context.c). The buffer is bound here
// (ggml_backend_view_init): ggml_backend_alloc_ctx_tensors() would skip it,
// and Vulkan silently drops tensors without one. The alias carries no flags
// (no PARAM, no OUTPUT), so nothing treats it as a parameter or an output.
//
// A source that is already a leaf (op NONE) is returned as is. A source with
// no memory yet is an R error: aliasing it would read whatever the bytes hold.
SEXP R_ggml_leaf_alias(SEXP ctx_ptr, SEXP src_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor  * src = (struct ggml_tensor *)  r_ptr_required(src_ptr, "source tensor");

    if (src->op == GGML_OP_NONE) {
        return src_ptr;
    }
    const struct ggml_tensor * root = src->view_src ? src->view_src : src;
    if (root->buffer == NULL || root->data == NULL || src->data == NULL) {
        error("ggml leaf alias: source tensor '%s' has no backend memory (never allocated or computed)",
              src->name);
    }

    struct ggml_tensor * t = ggml_view_tensor(ctx, src);
    if (t == NULL) {
        error("ggml leaf alias: failed to create the alias tensor");
    }
    ggml_format_name(t, "%s (leaf)", src->name);
    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
        error("ggml leaf alias: failed to bind the alias to the source buffer");
    }
    return R_MakeExternalPtr(t, R_NilValue, R_NilValue);
}

// Bind a view to its source's buffer if nothing has yet (ggml_backend_view_init).
// For views built in a context that ggml_backend_alloc_ctx_tensors() would skip
// -- one holding nothing that needs memory, e.g. only ggml_cpy() nodes into
// existing tensors -- where Vulkan would otherwise drop the node silently.
// A tensor that is not a view, or is already bound, is left as it is.
SEXP R_ggml_view_bind(SEXP t_ptr) {
    struct ggml_tensor * t = (struct ggml_tensor *) r_ptr_required(t_ptr, "tensor");
    if (t->view_src == NULL || t->buffer != NULL) {
        return t_ptr;
    }
    if (t->view_src->buffer == NULL || t->view_src->data == NULL) {
        error("ggml view bind: the source of '%s' has no backend memory", t->name);
    }
    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
        error("ggml view bind: failed to bind '%s' to its source buffer", t->name);
    }
    return t_ptr;
}

// AdamW step node: updates a, m and v IN PLACE when the graph runs; the result
// is a view of a. Every precondition is checked here as an R error, because
// ggml_opt_step_adamw() and its kernels GGML_ASSERT/ABORT on them, which would
// take the R session down. The kernels are F32-only (CPU ops-misc.cpp, Vulkan
// opt_step_adamw.comp), so an F16/BF16 weight is refused with the reason.
SEXP R_ggml_opt_step_adamw(SEXP ctx_ptr, SEXP a_ptr, SEXP grad_ptr, SEXP m_ptr,
                           SEXP v_ptr, SEXP params_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * a    = (struct ggml_tensor *) r_ptr_required(a_ptr,      "weight tensor");
    struct ggml_tensor * grad = (struct ggml_tensor *) r_ptr_required(grad_ptr,   "grad tensor");
    struct ggml_tensor * m    = (struct ggml_tensor *) r_ptr_required(m_ptr,      "m tensor");
    struct ggml_tensor * v    = (struct ggml_tensor *) r_ptr_required(v_ptr,      "v tensor");
    struct ggml_tensor * pars = (struct ggml_tensor *) r_ptr_required(params_ptr, "adamw_params tensor");

    const struct ggml_tensor * f32s[4] = { a, grad, m, v };
    const char * names[4] = { "weight", "grad", "m", "v" };
    for (int i = 0; i < 4; i++) {
        if (f32s[i]->type != GGML_TYPE_F32) {
            error("ggml_opt_step_adamw: %s is %s, but the AdamW kernels are F32-only",
                  names[i], ggml_type_name(f32s[i]->type));
        }
        if (!ggml_is_contiguous(f32s[i])) {
            error("ggml_opt_step_adamw: %s must be contiguous", names[i]);
        }
        if (i > 0 && !ggml_are_same_shape(a, f32s[i])) {
            error("ggml_opt_step_adamw: %s must have the same shape as the weight", names[i]);
        }
    }
    if (pars->type != GGML_TYPE_F32 || ggml_nelements(pars) != 7) {
        error("ggml_opt_step_adamw: adamw_params must be an F32 tensor of 7 elements "
              "(alpha, beta1, beta2, eps, wd, beta1h, beta2h)");
    }

    // ggml_opt_step_adamw() asserts FLAG_PARAM on the weight, but nothing after
    // construction reads it (the kernels do not). Leaving it set is NOT free:
    // ggml-graph.c turns a PARAM tensor into a graph node instead of a leaf, so a
    // persistent weight would change every later forward graph that uses it.
    // Set it for the call only and restore the caller's flags.
    const int32_t flags_before = a->flags;
    a->flags |= GGML_TENSOR_FLAG_PARAM;
    struct ggml_tensor * result = ggml_opt_step_adamw(ctx, a, grad, m, v, pars);
    a->flags = flags_before;
    if (result == NULL) {
        error("Failed to create opt_step_adamw operation");
    }

    // The node is a view of a: it needs no memory, only its buffer set. Do it
    // here when a already lives in a backend buffer. Relying on a later
    // ggml_backend_alloc_ctx_tensors() does NOT work: in a context holding
    // nothing but such views it returns early ("all tensors in the context are
    // already allocated", ggml-alloc.c) without initialising them, and Vulkan
    // then skips a node whose buffer is NULL -- silently: the graph "runs", the
    // launch is counted, and the weights never move.
    if (a->buffer != NULL && result->buffer == NULL) {
        if (ggml_backend_view_init(result) != GGML_STATUS_SUCCESS) {
            error("ggml_opt_step_adamw: failed to initialise the step node on the weight's buffer");
        }
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Mark a tensor as the loss to differentiate. ggml_build_backward_expand()
// asserts that the graph contains one, so without this the whole low-level
// autodiff path is unreachable from R.
SEXP R_ggml_set_loss(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) r_ptr_required(tensor_ptr, "tensor");

    ggml_set_loss(tensor);

    return tensor_ptr;
}

// Set tensor as input
SEXP R_ggml_set_input(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    // ggml_set_input asserts this (0.27); say it as an R error instead of aborting
    if (tensor->op != GGML_OP_NONE) {
        error("ggml_set_input: '%s' is the result of %s; only a leaf tensor (op NONE) can be an input",
              tensor->name, ggml_op_name(tensor->op));
    }
    ggml_set_input(tensor);
    return tensor_ptr;
}

// Set tensor as output
SEXP R_ggml_set_output(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    ggml_set_output(tensor);
    return tensor_ptr;
}

// Get tensor name
SEXP R_ggml_get_name(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) r_ptr_required(tensor_ptr, "tensor");

    const char * name = ggml_get_name(tensor);
    if (name == NULL || name[0] == '\0') {
        return R_NilValue;
    }
    return mkString(name);
}

// Internal (not exported): name of tensor->src[j], 0-based j; NULL when the
// slot is empty. Used by the scheduler tests to check that the scheduler
// leaves the caller's graph with its original src pointers.
SEXP R_ggml_tensor_src_name(SEXP tensor_ptr, SEXP j_sexp) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) r_ptr_required(tensor_ptr, "tensor");
    const int j = asInteger(j_sexp);
    if (j < 0 || j >= GGML_MAX_SRC) {
        Rf_error("src index %d out of range [0, %d)", j, GGML_MAX_SRC);
    }
    if (tensor->src[j] == NULL) {
        return R_NilValue;
    }
    return mkString(tensor->src[j]->name);
}

// ============================================================================
// Backend Functions - Direct Access
// ============================================================================

// Initialize CPU backend
// Finalizer: free the backend when its external pointer is GC'd.
// Cleared on manual R_ggml_backend_free, so this never double-frees.
static void r_ggml_backend_finalizer(SEXP ptr) {
    ggml_backend_t backend = (ggml_backend_t) R_ExternalPtrAddr(ptr);
    if (backend != NULL) {
        ggml_backend_free(backend);
        R_ClearExternalPtr(ptr);
    }
}

SEXP R_ggml_backend_cpu_init(void) {
    ggml_backend_t backend = ggml_backend_cpu_init();
    if (backend == NULL) {
        error("Failed to initialize CPU backend");
    }
    ggml_backend_cpu_set_n_threads(backend, ggmlR_get_n_threads());
    SEXP ptr = PROTECT(R_MakeExternalPtr(backend, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ptr, r_ggml_backend_finalizer, TRUE);
    UNPROTECT(1);
    return ptr;
}

// Free backend
SEXP R_ggml_backend_free(SEXP backend_ptr) {
    ggml_backend_t backend = (ggml_backend_t) r_ptr_freeable(backend_ptr, "backend");
    if (backend != NULL) {
        ggml_backend_free(backend);
        R_ClearExternalPtr(backend_ptr);
    }
    return R_NilValue;
}

// Set number of threads for CPU backend
SEXP R_ggml_backend_cpu_set_n_threads(SEXP backend_ptr, SEXP n_threads_sexp) {
    ggml_backend_t backend = (ggml_backend_t) R_ExternalPtrAddr(backend_ptr);
    if (backend == NULL) {
        error("Invalid backend pointer");
    }

    int n_threads = asInteger(n_threads_sexp);
    ggml_backend_cpu_set_n_threads(backend, n_threads);

    return R_NilValue;
}

// Internal (not exported): make the CPU backend abort its graph after it has
// computed `n_nodes` nodes (n_nodes <= 0 removes the hook). The callback only
// returns a flag -- it never raises an R error across the C boundary. Used by
// the scheduler tests to drive an error return out of a compute.
//
// n_nodes < 0: after |n_nodes| nodes call GGML_ABORT instead, which leaves
// through Rf_error (a longjmp past every C++ destructor on the way). Only safe
// with the backend at 1 thread: the callback runs on thread 0, and a longjmp
// out of an OpenMP region would strand the other threads at the barrier.
static int  r_cpu_abort_after_limit = 0;
static int  r_cpu_abort_after_count = 0;
static bool r_cpu_abort_after_fatal = false;

static bool r_cpu_abort_after_cb(void * data) {
    (void) data;
    if (++r_cpu_abort_after_count < r_cpu_abort_after_limit) {
        return false;
    }
    if (r_cpu_abort_after_fatal) {
        r_cpu_abort_after_fatal = false;   // one-shot: the hook stays set after the longjmp
        r_cpu_abort_after_limit = INT_MAX;
        GGML_ABORT("ggmlR test: forced abort after %d nodes", r_cpu_abort_after_count);
    }
    return true;
}

SEXP R_ggml_backend_cpu_abort_after(SEXP backend_ptr, SEXP n_nodes_sexp) {
    ggml_backend_t backend = (ggml_backend_t) R_ExternalPtrAddr(backend_ptr);
    if (backend == NULL) {
        error("Invalid backend pointer");
    }
    int n = asInteger(n_nodes_sexp);
    if (n == NA_INTEGER) {
        error("n_nodes must not be NA");
    }
    r_cpu_abort_after_fatal = n < 0;
    r_cpu_abort_after_limit = n < 0 ? -n : n;
    r_cpu_abort_after_count = 0;
    if (r_cpu_abort_after_limit > 0) {
        ggml_backend_cpu_set_abort_callback(backend, r_cpu_abort_after_cb, NULL);
    } else {
        ggml_backend_cpu_set_abort_callback(backend, NULL, NULL);
    }
    return R_NilValue;
}

// Compute graph with backend
SEXP R_ggml_backend_graph_compute(SEXP backend_ptr, SEXP graph_ptr) {
    ggml_backend_t backend = (ggml_backend_t) R_ExternalPtrAddr(backend_ptr);
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);

    if (backend == NULL || graph == NULL) {
        error("Invalid pointer");
    }

    // GGML_OP_CUSTOM runs a host function pointer -- CPU backend only.
    const char * bad = ggmlR_custom_check_backend(graph, backend);
    if (bad != NULL) {
        error("Custom op node '%s' cannot run on backend '%s': "
              "ggml_custom() kernels are CPU-only. Compute this graph on the "
              "CPU backend, or keep the custom node out of the GPU graph.",
              bad, ggml_backend_name(backend));
    }

    enum ggml_status status = ggml_backend_graph_compute(backend, graph);

    return ScalarInteger((int) status);
}

// Get backend name
SEXP R_ggml_backend_name(SEXP backend_ptr) {
    ggml_backend_t backend = (ggml_backend_t) R_ExternalPtrAddr(backend_ptr);
    if (backend == NULL) {
        error("Invalid backend pointer");
    }

    const char * name = ggml_backend_name(backend);
    return mkString(name);
}

// ============================================================================
// CNN Operations
// ============================================================================

// 1D Convolution
SEXP R_ggml_conv_1d(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr,
                    SEXP s0_sexp, SEXP p0_sexp, SEXP d0_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    int s0 = asInteger(s0_sexp);
    int p0 = asInteger(p0_sexp);
    int d0 = asInteger(d0_sexp);

    struct ggml_tensor * result = ggml_conv_1d(ctx, a, b, s0, p0, d0);

    if (result == NULL) {
        error("Failed to create conv_1d operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// 2D Convolution
SEXP R_ggml_conv_2d(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr,
                    SEXP s0_sexp, SEXP s1_sexp,
                    SEXP p0_sexp, SEXP p1_sexp,
                    SEXP d0_sexp, SEXP d1_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    int s0 = asInteger(s0_sexp);
    int s1 = asInteger(s1_sexp);
    int p0 = asInteger(p0_sexp);
    int p1 = asInteger(p1_sexp);
    int d0 = asInteger(d0_sexp);
    int d1 = asInteger(d1_sexp);

    struct ggml_tensor * result = ggml_conv_2d(ctx, a, b, s0, s1, p0, p1, d0, d1);

    if (result == NULL) {
        error("Failed to create conv_2d operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_conv_2d_direct(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr,
                           SEXP s0_sexp, SEXP s1_sexp,
                           SEXP p0_sexp, SEXP p1_sexp,
                           SEXP d0_sexp, SEXP d1_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    int s0 = asInteger(s0_sexp);
    int s1 = asInteger(s1_sexp);
    int p0 = asInteger(p0_sexp);
    int p1 = asInteger(p1_sexp);
    int d0 = asInteger(d0_sexp);
    int d1 = asInteger(d1_sexp);

    struct ggml_tensor * result = ggml_conv_2d_direct(ctx, a, b, s0, s1, p0, p1, d0, d1);

    if (result == NULL) {
        error("Failed to create conv_2d_direct operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Transposed 1D Convolution
SEXP R_ggml_conv_transpose_1d(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr,
                               SEXP s0_sexp, SEXP p0_sexp, SEXP d0_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    int s0 = asInteger(s0_sexp);
    int p0 = asInteger(p0_sexp);
    int d0 = asInteger(d0_sexp);

    struct ggml_tensor * result = ggml_conv_transpose_1d(ctx, a, b, s0, p0, d0);

    if (result == NULL) {
        error("Failed to create conv_transpose_1d operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Depthwise 1D Convolution
SEXP R_ggml_conv_1d_dw(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr,
                       SEXP s0_sexp, SEXP p0_sexp, SEXP d0_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_conv_1d_dw(ctx, a, b,
        asInteger(s0_sexp), asInteger(p0_sexp), asInteger(d0_sexp));

    if (result == NULL) {
        error("Failed to create conv_1d_dw operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Depthwise 2D Convolution
SEXP R_ggml_conv_2d_dw(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr,
                       SEXP s0_sexp, SEXP s1_sexp,
                       SEXP p0_sexp, SEXP p1_sexp,
                       SEXP d0_sexp, SEXP d1_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_conv_2d_dw(ctx, a, b,
        asInteger(s0_sexp), asInteger(s1_sexp),
        asInteger(p0_sexp), asInteger(p1_sexp),
        asInteger(d0_sexp), asInteger(d1_sexp));

    if (result == NULL) {
        error("Failed to create conv_2d_dw operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Depthwise 2D Convolution (direct, no im2col)
SEXP R_ggml_conv_2d_dw_direct(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr,
                              SEXP s0_sexp, SEXP s1_sexp,
                              SEXP p0_sexp, SEXP p1_sexp,
                              SEXP d0_sexp, SEXP d1_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_conv_2d_dw_direct(ctx, a, b,
        asInteger(s0_sexp), asInteger(s1_sexp),
        asInteger(p0_sexp), asInteger(p1_sexp),
        asInteger(d0_sexp), asInteger(d1_sexp));

    if (result == NULL) {
        error("Failed to create conv_2d_dw_direct operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Transposed 2D Convolution (zero padding)
SEXP R_ggml_conv_transpose_2d_p0(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP stride_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_conv_transpose_2d_p0(ctx, a, b, asInteger(stride_sexp));

    if (result == NULL) {
        error("Failed to create conv_transpose_2d_p0 operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Arange: 1D tensor [start, stop) with step
SEXP R_ggml_arange(SEXP ctx_ptr, SEXP start_sexp, SEXP stop_sexp, SEXP step_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    if (ctx == NULL) {
        error("Invalid context pointer");
    }

    struct ggml_tensor * result = ggml_arange(ctx,
        (float) asReal(start_sexp), (float) asReal(stop_sexp), (float) asReal(step_sexp));

    if (result == NULL) {
        error("Failed to create arange operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Roll: circular shift along dims 0..3
SEXP R_ggml_roll(SEXP ctx_ptr, SEXP a_ptr,
                 SEXP shift0_sexp, SEXP shift1_sexp, SEXP shift2_sexp, SEXP shift3_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_roll(ctx, a,
        asInteger(shift0_sexp), asInteger(shift1_sexp),
        asInteger(shift2_sexp), asInteger(shift3_sexp));

    if (result == NULL) {
        error("Failed to create roll operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Reflective 1D padding
SEXP R_ggml_pad_reflect_1d(SEXP ctx_ptr, SEXP a_ptr, SEXP p0_sexp, SEXP p1_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_pad_reflect_1d(ctx, a,
        asInteger(p0_sexp), asInteger(p1_sexp));

    if (result == NULL) {
        error("Failed to create pad_reflect_1d operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Relative position: gather rel-pos rows
SEXP R_ggml_get_rel_pos(SEXP ctx_ptr, SEXP a_ptr, SEXP qh_sexp, SEXP kh_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_get_rel_pos(ctx, a,
        asInteger(qh_sexp), asInteger(kh_sexp));

    if (result == NULL) {
        error("Failed to create get_rel_pos operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Relative position: add rel-pos bias (width + height)
SEXP R_ggml_add_rel_pos(SEXP ctx_ptr, SEXP a_ptr, SEXP pw_ptr, SEXP ph_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * pw = (struct ggml_tensor *) R_ExternalPtrAddr(pw_ptr);
    struct ggml_tensor * ph = (struct ggml_tensor *) R_ExternalPtrAddr(ph_ptr);

    if (ctx == NULL || a == NULL || pw == NULL || ph == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_add_rel_pos(ctx, a, pw, ph);

    if (result == NULL) {
        error("Failed to create add_rel_pos operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Window partition
SEXP R_ggml_win_part(SEXP ctx_ptr, SEXP a_ptr, SEXP w_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_win_part(ctx, a, asInteger(w_sexp));

    if (result == NULL) {
        error("Failed to create win_part operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Window un-partition
SEXP R_ggml_win_unpart(SEXP ctx_ptr, SEXP a_ptr, SEXP w0_sexp, SEXP h0_sexp, SEXP w_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_win_unpart(ctx, a,
        asInteger(w0_sexp), asInteger(h0_sexp), asInteger(w_sexp));

    if (result == NULL) {
        error("Failed to create win_unpart operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// 1D Pooling
// op: 0 = max, 1 = avg
SEXP R_ggml_pool_1d(SEXP ctx_ptr, SEXP a_ptr, SEXP op_sexp,
                    SEXP k0_sexp, SEXP s0_sexp, SEXP p0_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int op_int = asInteger(op_sexp);
    enum ggml_op_pool op = (op_int == 0) ? GGML_OP_POOL_MAX : GGML_OP_POOL_AVG;
    int k0 = asInteger(k0_sexp);
    int s0 = asInteger(s0_sexp);
    int p0 = asInteger(p0_sexp);

    // The CPU kernel GGML_ASSERTs k0 == s0 and p0 == 0 (abort would take R
    // down). The graph is built before its backend is known, so the CPU limits
    // apply to every backend.
    if (k0 == NA_INTEGER || k0 < 1) {
        error("ggml_pool_1d: k0 must be a positive integer");
    }
    if (s0 != k0) {
        error("ggml_pool_1d: only s0 == k0 is supported (got k0 = %d, s0 = %d)", k0, s0);
    }
    if (p0 != 0) {
        error("ggml_pool_1d: padding is not supported (got p0 = %d)", p0);
    }

    struct ggml_tensor * result = ggml_pool_1d(ctx, a, op, k0, s0, p0);

    if (result == NULL) {
        error("Failed to create pool_1d operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// 2D Pooling
// op: 0 = max, 1 = avg
SEXP R_ggml_pool_2d(SEXP ctx_ptr, SEXP a_ptr, SEXP op_sexp,
                    SEXP k0_sexp, SEXP k1_sexp,
                    SEXP s0_sexp, SEXP s1_sexp,
                    SEXP p0_sexp, SEXP p1_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int op_int = asInteger(op_sexp);
    enum ggml_op_pool op = (op_int == 0) ? GGML_OP_POOL_MAX : GGML_OP_POOL_AVG;
    int k0 = asInteger(k0_sexp);
    int k1 = asInteger(k1_sexp);
    int s0 = asInteger(s0_sexp);
    int s1 = asInteger(s1_sexp);
    float p0 = (float) asReal(p0_sexp);
    float p1 = (float) asReal(p1_sexp);

    struct ggml_tensor * result = ggml_pool_2d(ctx, a, op, k0, k1, s0, s1, p0, p1);

    if (result == NULL) {
        error("Failed to create pool_2d operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ggmlR: gradient of ggml_pool_2d w.r.t. its input. a = grad of the pooled
// output, af = forward input (result has its shape).
SEXP R_ggml_pool_2d_back(SEXP ctx_ptr, SEXP a_ptr, SEXP af_ptr, SEXP op_sexp,
                         SEXP k0_sexp, SEXP k1_sexp,
                         SEXP s0_sexp, SEXP s1_sexp,
                         SEXP p0_sexp, SEXP p1_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a  = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * af = (struct ggml_tensor *) R_ExternalPtrAddr(af_ptr);

    if (ctx == NULL || a == NULL || af == NULL) {
        error("Invalid pointer");
    }

    int op_int = asInteger(op_sexp);
    enum ggml_op_pool op = (op_int == 0) ? GGML_OP_POOL_MAX : GGML_OP_POOL_AVG;

    struct ggml_tensor * result = ggml_pool_2d_back(ctx, a, af, op,
        asInteger(k0_sexp), asInteger(k1_sexp),
        asInteger(s0_sexp), asInteger(s1_sexp),
        (float) asReal(p0_sexp), (float) asReal(p1_sexp));

    if (result == NULL) {
        error("Failed to create pool_2d_back operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Image to Column (for efficient convolution)
SEXP R_ggml_im2col(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr,
                   SEXP s0_sexp, SEXP s1_sexp,
                   SEXP p0_sexp, SEXP p1_sexp,
                   SEXP d0_sexp, SEXP d1_sexp,
                   SEXP is_2D_sexp, SEXP dst_type_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }

    int s0 = asInteger(s0_sexp);
    int s1 = asInteger(s1_sexp);
    int p0 = asInteger(p0_sexp);
    int p1 = asInteger(p1_sexp);
    int d0 = asInteger(d0_sexp);
    int d1 = asInteger(d1_sexp);
    bool is_2D = asLogical(is_2D_sexp);
    enum ggml_type dst_type = (enum ggml_type) asInteger(dst_type_sexp);

    struct ggml_tensor * result = ggml_im2col(ctx, a, b, s0, s1, p0, p1, d0, d1, is_2D, dst_type);

    if (result == NULL) {
        error("Failed to create im2col operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Backward of im2col: scatter-add the column gradient back onto the image.
// a = gradient of the im2col output, b = the convolution kernel (only its KW,
// KH are read), ne = the shape of the im2col input (4 values). This is the
// order the kernels read (src0 = gradient, src1 = kernel; CPU
// ggml_compute_forward_im2col_back_f32, Vulkan ggml_vk_im2col_back) and the
// order ggml-graph.c's IM2COL rule calls it with (upstream's ggml.h comments
// had them swapped; ours are corrected). F32 only: Vulkan's supports_op
// requires both sources F32.
SEXP R_ggml_im2col_back(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP ne_sexp,
                        SEXP s0_sexp, SEXP s1_sexp,
                        SEXP p0_sexp, SEXP p1_sexp,
                        SEXP d0_sexp, SEXP d1_sexp,
                        SEXP is_2D_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
        error("ggml_im2col_back: kernel and gradient must be F32");
    }
    if (XLENGTH(ne_sexp) != 4) {
        error("ggml_im2col_back: ne must have 4 values");
    }

    int64_t ne[4];
    SEXP ne_real = PROTECT(coerceVector(ne_sexp, REALSXP));
    for (int i = 0; i < 4; i++) {
        double v = REAL(ne_real)[i];
        if (!(v >= 1)) {
            UNPROTECT(1);
            error("ggml_im2col_back: ne values must be >= 1");
        }
        ne[i] = (int64_t) v;
    }
    UNPROTECT(1);

    struct ggml_tensor * result = ggml_im2col_back(ctx, a, b, ne,
        asInteger(s0_sexp), asInteger(s1_sexp),
        asInteger(p0_sexp), asInteger(p1_sexp),
        asInteger(d0_sexp), asInteger(d1_sexp),
        asLogical(is_2D_sexp));

    if (result == NULL) {
        error("Failed to create im2col_back operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ggml 0.27: SwiGLU with clamped inputs. b = NULL splits a in halves.
SEXP R_ggml_swiglu_clamp(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP limit_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = Rf_isNull(b_ptr) ? NULL : (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || (!Rf_isNull(b_ptr) && b == NULL)) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_swiglu_clamp(ctx, a, b, (float) asReal(limit_sexp));

    if (result == NULL) {
        error("Failed to create SwiGLU clamp operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ggml 0.27: scatter-add GEMM columns back into a 1D signal.
SEXP R_ggml_col2im_1d(SEXP ctx_ptr, SEXP a_ptr, SEXP s0_sexp, SEXP oc_sexp, SEXP p0_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    struct ggml_tensor * result = ggml_col2im_1d(ctx, a, asInteger(s0_sexp), asInteger(oc_sexp), asInteger(p0_sexp));

    if (result == NULL) {
        error("Failed to create col2im_1d operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ggml 0.27: rotate only dims [n_offs, n_offs + n_dims) of an existing RoPE node.
// Modifies the node in place and returns it.
SEXP R_ggml_rope_set_offset(SEXP a_ptr, SEXP n_offs_sexp) {
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (a == NULL) {
        error("Invalid pointer");
    }
    if (a->op != GGML_OP_ROPE && a->op != GGML_OP_ROPE_BACK) {
        error("ggml_rope_set_offset: tensor is not a RoPE node");
    }
    const int n_offs = asInteger(n_offs_sexp);
    if (n_offs == NA_INTEGER || n_offs < 0 || n_offs % 2 != 0) {
        error("ggml_rope_set_offset: n_offs must be a non-negative even integer");
    }
    if (ggml_get_op_params_i32(a, 2) == GGML_ROPE_TYPE_VISION) {
        error("ggml_rope_set_offset: vision RoPE is not supported");
    }
    if (n_offs + ggml_get_op_params_i32(a, 1) > a->ne[0]) {
        error("ggml_rope_set_offset: n_offs + n_dims exceeds ne[0]");
    }

    ggml_rope_set_offset(a, n_offs);
    return a_ptr;
}

// ggml 0.27: tell the backend that src0 of a MUL_MAT node is a Hadamard
// matrix (Vulkan then runs a fast Walsh-Hadamard transform instead).
// Modifies the node in place and returns it.
SEXP R_ggml_mul_mat_set_hint(SEXP a_ptr, SEXP hint_sexp) {
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (a == NULL) {
        error("Invalid pointer");
    }
    if (a->op != GGML_OP_MUL_MAT) {
        error("ggml_mul_mat_set_hint: tensor is not a MUL_MAT node");
    }
    const int hint = asInteger(hint_sexp);
    if (hint != GGML_HINT_NONE && hint != GGML_HINT_SRC0_IS_HADAMARD) {
        error("ggml_mul_mat_set_hint: unknown hint %d", hint);
    }
    // The CPU fwht kernel GGML_ASSERTs these (abort would take R down).
    if (hint == GGML_HINT_SRC0_IS_HADAMARD) {
        const int64_t n = a->src[1]->ne[0];
        if (a->src[1]->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32) {
            error("ggml_mul_mat_set_hint: Hadamard hint needs F32 b and result");
        }
        if (n <= 0 || (n & (n - 1)) != 0) {
            error("ggml_mul_mat_set_hint: Hadamard hint needs a power-of-two row length, got %lld",
                  (long long) n);
        }
    }

    ggml_mul_mat_set_hint(a, (enum ggml_op_hint) hint);
    return a_ptr;
}

// ggml 0.27: treat the finite mask entries of a FLASH_ATTN_EXT node as a
// sparse K/V set of at most n_kv_max positions per row (0 disables).
// Modifies the node in place and returns it.
SEXP R_ggml_flash_attn_ext_set_n_kv_max(SEXP a_ptr, SEXP n_kv_max_sexp) {
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (a == NULL) {
        error("Invalid pointer");
    }
    if (a->op != GGML_OP_FLASH_ATTN_EXT) {
        error("ggml_flash_attn_ext_set_n_kv_max: tensor is not a FLASH_ATTN_EXT node");
    }
    const int n_kv_max = asInteger(n_kv_max_sexp);
    if (n_kv_max == NA_INTEGER || n_kv_max < 0) {
        error("ggml_flash_attn_ext_set_n_kv_max: n_kv_max must be a non-negative integer");
    }

    ggml_flash_attn_ext_set_n_kv_max(a, n_kv_max);
    return a_ptr;
}

// 3D convolution, set_rows: the builders GGML_ASSERT their shape rules, which
// would abort the R session -- check them here and raise R errors instead.

static int64_t r_conv_out_size(int64_t ins, int64_t ks, int s, int p, int d) {
    return (ins + 2 * (int64_t) p - (int64_t) d * (ks - 1) - 1) / s + 1;
}

static void r_conv3d_check_params(const int * s, const int * p, const int * d) {
    for (int i = 0; i < 3; i++) {
        if (s[i] <= 0 || d[i] <= 0 || p[i] < 0) {
            error("stride and dilation must be positive, padding non-negative");
        }
    }
}

// a: kernel [KW, KH, KD, IC * OC], b: input [IW, IH, ID, IC * N]
static void r_conv3d_check_shapes(const struct ggml_tensor * a, const struct ggml_tensor * b,
                                  int64_t ic, int64_t oc, int64_t n,
                                  const int * s, const int * p, const int * d) {
    if (a->ne[3] != ic * oc) {
        error("kernel ne[3] (%lld) must equal IC * OC (%lld)", (long long) a->ne[3], (long long) (ic * oc));
    }
    if (b->ne[3] != ic * n) {
        error("input ne[3] (%lld) must equal IC * N (%lld)", (long long) b->ne[3], (long long) (ic * n));
    }
    for (int i = 0; i < 3; i++) {
        if (r_conv_out_size(b->ne[i], a->ne[i], s[i], p[i], d[i]) <= 0) {
            error("input is smaller than the dilated kernel along dim %d", i);
        }
    }
}

static int r_int_arg(SEXP x) {
    const int v = asInteger(x);
    if (v == NA_INTEGER) {
        error("integer argument is NA");
    }
    return v;
}

SEXP R_ggml_im2col_3d(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP ic_sexp,
                      SEXP s_sexp, SEXP p_sexp, SEXP d_sexp, SEXP dst_type_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }
    const int ic = r_int_arg(ic_sexp);
    if (ic <= 0 || a->ne[3] % ic != 0 || b->ne[3] % ic != 0) {
        error("IC must be positive and divide ne[3] of both the kernel and the input");
    }
    const int s[3] = { INTEGER(s_sexp)[0], INTEGER(s_sexp)[1], INTEGER(s_sexp)[2] };
    const int p[3] = { INTEGER(p_sexp)[0], INTEGER(p_sexp)[1], INTEGER(p_sexp)[2] };
    const int d[3] = { INTEGER(d_sexp)[0], INTEGER(d_sexp)[1], INTEGER(d_sexp)[2] };
    r_conv3d_check_params(s, p, d);
    r_conv3d_check_shapes(a, b, ic, a->ne[3] / ic, b->ne[3] / ic, s, p, d);
    const enum ggml_type dst_type = (enum ggml_type) r_int_arg(dst_type_sexp);
    if (dst_type != GGML_TYPE_F32 && dst_type != GGML_TYPE_F16) {
        error("dst_type must be GGML_TYPE_F32 or GGML_TYPE_F16");
    }

    struct ggml_tensor * result = ggml_im2col_3d(ctx, a, b, ic, s[0], s[1], s[2],
                                                 p[0], p[1], p[2], d[0], d[1], d[2], dst_type);
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_conv_3d(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP ic_sexp,
                    SEXP s_sexp, SEXP p_sexp, SEXP d_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }
    const int ic = r_int_arg(ic_sexp);
    if (ic <= 0 || a->ne[3] % ic != 0 || b->ne[3] % ic != 0) {
        error("IC must be positive and divide ne[3] of both the kernel and the input");
    }
    const int s[3] = { INTEGER(s_sexp)[0], INTEGER(s_sexp)[1], INTEGER(s_sexp)[2] };
    const int p[3] = { INTEGER(p_sexp)[0], INTEGER(p_sexp)[1], INTEGER(p_sexp)[2] };
    const int d[3] = { INTEGER(d_sexp)[0], INTEGER(d_sexp)[1], INTEGER(d_sexp)[2] };
    r_conv3d_check_params(s, p, d);
    r_conv3d_check_shapes(a, b, ic, a->ne[3] / ic, b->ne[3] / ic, s, p, d);

    struct ggml_tensor * result = ggml_conv_3d(ctx, a, b, ic, s[0], s[1], s[2],
                                               p[0], p[1], p[2], d[0], d[1], d[2]);
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_conv_3d_direct(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr,
                           SEXP s_sexp, SEXP p_sexp, SEXP d_sexp,
                           SEXP ic_sexp, SEXP n_sexp, SEXP oc_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }
    const int ic = r_int_arg(ic_sexp);
    const int n  = r_int_arg(n_sexp);
    const int oc = r_int_arg(oc_sexp);
    if (ic <= 0 || n <= 0 || oc <= 0) {
        error("n_channels, n_batch and n_channels_out must be positive");
    }
    const int s[3] = { INTEGER(s_sexp)[0], INTEGER(s_sexp)[1], INTEGER(s_sexp)[2] };
    const int p[3] = { INTEGER(p_sexp)[0], INTEGER(p_sexp)[1], INTEGER(p_sexp)[2] };
    const int d[3] = { INTEGER(d_sexp)[0], INTEGER(d_sexp)[1], INTEGER(d_sexp)[2] };
    r_conv3d_check_params(s, p, d);
    r_conv3d_check_shapes(a, b, ic, oc, n, s, p, d);

    struct ggml_tensor * result = ggml_conv_3d_direct(ctx, a, b, s[0], s[1], s[2],
                                                      p[0], p[1], p[2], d[0], d[1], d[2],
                                                      ic, n, oc);
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_set_rows(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP c_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    struct ggml_tensor * c = (struct ggml_tensor *) R_ExternalPtrAddr(c_ptr);
    if (ctx == NULL || a == NULL || b == NULL || c == NULL) {
        error("Invalid pointer");
    }
    if (b->type != GGML_TYPE_F32 && b->type != GGML_TYPE_F16) {
        error("ggml_set_rows: source b must be F32 or F16");
    }
    if (c->type != GGML_TYPE_I32 && c->type != GGML_TYPE_I64) {
        error("ggml_set_rows: row indices c must be I32 or I64");
    }
    if (a->ne[0] != b->ne[0] || a->ne[2] != b->ne[2] || a->ne[3] != b->ne[3]) {
        error("ggml_set_rows: a and b must agree in ne[0], ne[2] and ne[3]");
    }
    if (b->ne[1] != c->ne[0]) {
        error("ggml_set_rows: c must hold one index per row of b (c ne[0] == b ne[1])");
    }
    if (c->ne[3] != 1 || b->ne[2] % c->ne[1] != 0 || b->ne[3] % c->ne[2] != 0) {
        error("ggml_set_rows: c must broadcast over b (b ne[2] %% c ne[1] == 0, b ne[3] %% c ne[2] == 0, c ne[3] == 1)");
    }
    if (a->ne[4] != b->ne[4] || c->ne[4] != b->ne[4]) {
        error("ggml_set_rows: a, b and c must agree in ne[4] (no broadcast over it)");
    }
    if (!ggml_is_contiguous_rows(a) || !ggml_is_contiguous_rows(b)) {
        error("ggml_set_rows: a and b must have contiguous rows");
    }

    struct ggml_tensor * result = ggml_set_rows(ctx, a, b, c);
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Quantization Functions
// ============================================================================

// Initialize quantization tables for a type
SEXP R_ggml_quantize_init(SEXP type_sexp) {
    enum ggml_type type = (enum ggml_type) asInteger(type_sexp);
    ggml_quantize_init(type);
    return R_NilValue;
}

// Free quantization resources
SEXP R_ggml_quantize_free(void) {
    ggml_quantize_free();
    return R_NilValue;
}

// ============================================================================
// In-place Operations (Memory-efficient, 2-3x memory savings)
// ============================================================================

// Binary inplace operations (ctx, a, b) -> view(a)

SEXP R_ggml_add_inplace(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_add_inplace(ctx, a, b);

    if (result == NULL) {
        error("Failed to create add_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_sub_inplace(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_sub_inplace(ctx, a, b);

    if (result == NULL) {
        error("Failed to create sub_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_mul_inplace(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_mul_inplace(ctx, a, b);

    if (result == NULL) {
        error("Failed to create mul_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_div_inplace(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);

    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_div_inplace(ctx, a, b);

    if (result == NULL) {
        error("Failed to create div_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Unary inplace math operations (ctx, a) -> view(a)

SEXP R_ggml_sqr_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_sqr_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create sqr_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_sqrt_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_sqrt_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create sqrt_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_exp_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_exp_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create exp_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_log_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_log_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create log_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_abs_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_abs_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create abs_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_neg_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_neg_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create neg_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_ceil_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_ceil_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create ceil_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_floor_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_floor_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create floor_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_round_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_round_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create round_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Activation inplace operations (ctx, a) -> view(a)

SEXP R_ggml_relu_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_relu_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create relu_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_gelu_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_gelu_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create gelu_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_silu_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_silu_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create silu_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_sigmoid_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_sigmoid_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create sigmoid_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_tanh_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_tanh_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create tanh_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_softplus_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_softplus_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create softplus_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_elu_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_elu_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create elu_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Scale inplace (ctx, a, s) -> view(a)

SEXP R_ggml_scale_inplace(SEXP ctx_ptr, SEXP a_ptr, SEXP s) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    float scale = (float) asReal(s);
    struct ggml_tensor * result = ggml_scale_inplace(ctx, a, scale);

    if (result == NULL) {
        error("Failed to create scale_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Dup inplace (ctx, a) -> view(a)

SEXP R_ggml_dup_inplace(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer (context or tensor is NULL)");
    }

    struct ggml_tensor * result = ggml_dup_inplace(ctx, a);

    if (result == NULL) {
        error("Failed to create dup_inplace operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Check if quantization type requires importance matrix
SEXP R_ggml_quantize_requires_imatrix(SEXP type_sexp) {
    enum ggml_type type = (enum ggml_type) asInteger(type_sexp);
    bool requires = ggml_quantize_requires_imatrix(type);
    return ScalarLogical(requires);
}

// Quantize a chunk of data
// Returns the number of bytes written to dst
SEXP R_ggml_quantize_chunk(SEXP type_sexp, SEXP src_sexp, SEXP nrows_sexp, SEXP n_per_row_sexp) {
    enum ggml_type type = (enum ggml_type) asInteger(type_sexp);

    // Get source data from R numeric vector
    int n = length(src_sexp);
    double * r_src = REAL(src_sexp);

    // Convert to float
    float * src = (float *) R_alloc(n, sizeof(float));
    for (int i = 0; i < n; i++) {
        src[i] = (float) r_src[i];
    }

    int64_t nrows = (int64_t) asReal(nrows_sexp);
    int64_t n_per_row = (int64_t) asReal(n_per_row_sexp);

    // Calculate output size
    size_t type_size = ggml_type_size(type);
    int64_t blck_size = ggml_blck_size(type);
    size_t dst_size = (n_per_row / blck_size) * type_size * nrows;

    // Allocate destination buffer
    void * dst = R_alloc(dst_size, 1);

    // Perform quantization
    size_t result = ggml_quantize_chunk(type, src, dst, 0, nrows, n_per_row, NULL);

    // Create raw vector with quantized data
    SEXP out = PROTECT(allocVector(RAWSXP, result));
    memcpy(RAW(out), dst, result);

    UNPROTECT(1);
    return out;
}

// ============================================================================
// Type System Functions
// ============================================================================

// Get type name as string
SEXP R_ggml_type_name(SEXP type_sexp) {
    enum ggml_type type = (enum ggml_type) asInteger(type_sexp);
    const char * name = ggml_type_name(type);
    return mkString(name ? name : "unknown");
}

// Get type size as float (for quantized types)
SEXP R_ggml_type_sizef(SEXP type_sexp) {
    enum ggml_type type = (enum ggml_type) asInteger(type_sexp);
    double sizef = (double)ggml_row_size(type, 1);
    return ScalarReal(sizef);
}

// Get block size for type
SEXP R_ggml_blck_size(SEXP type_sexp) {
    enum ggml_type type = (enum ggml_type) asInteger(type_sexp);
    int64_t blck = ggml_blck_size(type);
    return ScalarReal((double)blck);
}

// Check if type is quantized
SEXP R_ggml_is_quantized(SEXP type_sexp) {
    enum ggml_type type = (enum ggml_type) asInteger(type_sexp);
    bool quantized = ggml_is_quantized(type);
    return ScalarLogical(quantized);
}

// Convert ftype to ggml_type
SEXP R_ggml_ftype_to_ggml_type(SEXP ftype_sexp) {
    enum ggml_ftype ftype = (enum ggml_ftype) asInteger(ftype_sexp);
    enum ggml_type type = ggml_ftype_to_ggml_type(ftype);
    return ScalarInteger((int)type);
}

// ============================================================================
// Operation Info Functions
// ============================================================================

// Get operation name
SEXP R_ggml_op_name(SEXP op_sexp) {
    enum ggml_op op = (enum ggml_op) asInteger(op_sexp);
    const char * name = ggml_op_name(op);
    return mkString(name ? name : "unknown");
}

// Get operation symbol
SEXP R_ggml_op_symbol(SEXP op_sexp) {
    enum ggml_op op = (enum ggml_op) asInteger(op_sexp);
    const char * symbol = ggml_op_symbol(op);
    return mkString(symbol ? symbol : "?");
}

// Get unary operation name
SEXP R_ggml_unary_op_name(SEXP op_sexp) {
    enum ggml_unary_op op = (enum ggml_unary_op) asInteger(op_sexp);
    const char * name = ggml_unary_op_name(op);
    return mkString(name ? name : "unknown");
}

// Get operation description from tensor
SEXP R_ggml_op_desc(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    const char * desc = ggml_op_desc(tensor);
    return mkString(desc ? desc : "");
}

// Get unary op from tensor
SEXP R_ggml_get_unary_op(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) r_ptr_required(tensor_ptr, "tensor");
    enum ggml_unary_op op = ggml_get_unary_op(tensor);
    return ScalarInteger((int)op);
}

// ============================================================================
// CPU Feature Detection Functions
// ============================================================================

// x86 SIMD features
SEXP R_ggml_cpu_has_sse3(void) {
    return ScalarLogical(ggml_cpu_has_sse3());
}

SEXP R_ggml_cpu_has_ssse3(void) {
    return ScalarLogical(ggml_cpu_has_ssse3());
}

SEXP R_ggml_cpu_has_avx(void) {
    return ScalarLogical(ggml_cpu_has_avx());
}

SEXP R_ggml_cpu_has_avx_vnni(void) {
    return ScalarLogical(ggml_cpu_has_avx_vnni());
}

SEXP R_ggml_cpu_has_avx2(void) {
    return ScalarLogical(ggml_cpu_has_avx2());
}

SEXP R_ggml_cpu_has_bmi2(void) {
    return ScalarLogical(ggml_cpu_has_bmi2());
}

SEXP R_ggml_cpu_has_f16c(void) {
    return ScalarLogical(ggml_cpu_has_f16c());
}

SEXP R_ggml_cpu_has_fma(void) {
    return ScalarLogical(ggml_cpu_has_fma());
}

SEXP R_ggml_cpu_has_avx512(void) {
    return ScalarLogical(ggml_cpu_has_avx512());
}

SEXP R_ggml_cpu_has_avx512_vbmi(void) {
    return ScalarLogical(ggml_cpu_has_avx512_vbmi());
}

SEXP R_ggml_cpu_has_avx512_vnni(void) {
    return ScalarLogical(ggml_cpu_has_avx512_vnni());
}

SEXP R_ggml_cpu_has_avx512_bf16(void) {
    return ScalarLogical(ggml_cpu_has_avx512_bf16());
}

SEXP R_ggml_cpu_has_amx_int8(void) {
    return ScalarLogical(ggml_cpu_has_amx_int8());
}

// ARM SIMD features
SEXP R_ggml_cpu_has_neon(void) {
    return ScalarLogical(ggml_cpu_has_neon());
}

SEXP R_ggml_cpu_has_arm_fma(void) {
    return ScalarLogical(ggml_cpu_has_arm_fma());
}

SEXP R_ggml_cpu_has_fp16_va(void) {
    return ScalarLogical(ggml_cpu_has_fp16_va());
}

SEXP R_ggml_cpu_has_dotprod(void) {
    return ScalarLogical(ggml_cpu_has_dotprod());
}

SEXP R_ggml_cpu_has_matmul_int8(void) {
    return ScalarLogical(ggml_cpu_has_matmul_int8());
}

SEXP R_ggml_cpu_has_sve(void) {
    return ScalarLogical(ggml_cpu_has_sve());
}

SEXP R_ggml_cpu_get_sve_cnt(void) {
    return ScalarInteger(ggml_cpu_get_sve_cnt());
}

SEXP R_ggml_cpu_has_sme(void) {
    return ScalarLogical(ggml_cpu_has_sme());
}

SEXP R_ggml_cpu_has_sme2(void) {
    return ScalarLogical(ggml_cpu_has_sme2());
}

// Other architectures
SEXP R_ggml_cpu_has_riscv_v(void) {
    return ScalarLogical(ggml_cpu_has_riscv_v());
}

SEXP R_ggml_cpu_get_rvv_vlen(void) {
    return ScalarInteger(ggml_cpu_get_rvv_vlen());
}

SEXP R_ggml_cpu_has_vsx(void) {
    return ScalarLogical(ggml_cpu_has_vsx());
}

SEXP R_ggml_cpu_has_vxe(void) {
    return ScalarLogical(ggml_cpu_has_vxe());
}

SEXP R_ggml_cpu_has_wasm_simd(void) {
    return ScalarLogical(ggml_cpu_has_wasm_simd());
}

SEXP R_ggml_cpu_has_llamafile(void) {
    return ScalarLogical(ggml_cpu_has_llamafile());
}

// ============================================================================
// Tensor Layout/Contiguity Functions
// ============================================================================

// Check contiguity at different dimensions
SEXP R_ggml_is_contiguous_0(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    return ScalarLogical(ggml_is_contiguous_0(tensor));
}

SEXP R_ggml_is_contiguous_1(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    return ScalarLogical(ggml_is_contiguous_1(tensor));
}

SEXP R_ggml_is_contiguous_2(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    return ScalarLogical(ggml_is_contiguous_2(tensor));
}

SEXP R_ggml_is_contiguous_to_1(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    return ScalarLogical(ggml_is_contiguous_to_1(tensor));
}

SEXP R_ggml_is_contiguous_to_2(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    return ScalarLogical(ggml_is_contiguous_to_2(tensor));
}

SEXP R_ggml_is_contiguous_to_3(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    return ScalarLogical(ggml_is_contiguous_to_3(tensor));
}

// Check if tensor is contiguously allocated (data pointer is valid)
SEXP R_ggml_is_contiguously_allocated(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    return ScalarLogical(ggml_is_contiguously_allocated(tensor));
}

// Check channel-wise contiguity (for CNN operations)
SEXP R_ggml_is_contiguous_channels(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) r_ptr_required(tensor_ptr, "tensor");
    return ScalarLogical(ggml_is_contiguous_channels(tensor));
}

// Check row-wise contiguity (for matrix operations)
SEXP R_ggml_is_contiguous_rows(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    return ScalarLogical(ggml_is_contiguous_rows(tensor));
}

// Compare tensor strides
SEXP R_ggml_are_same_stride(SEXP a_ptr, SEXP b_ptr) {
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    if (a == NULL || b == NULL) {
        error("Invalid tensor pointer");
    }
    return ScalarLogical(ggml_are_same_stride(a, b));
}

// Check if tensor a can be repeated to match tensor b
SEXP R_ggml_can_repeat(SEXP a_ptr, SEXP b_ptr) {
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    if (a == NULL || b == NULL) {
        error("Invalid tensor pointer");
    }
    return ScalarLogical(ggml_can_repeat(a, b));
}

// Count equal elements between two tensors
SEXP R_ggml_count_equal(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }
    struct ggml_tensor * result = ggml_count_equal(ctx, a, b);
    if (result == NULL) {
        error("Failed to create count_equal operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// RoPE multi backward
SEXP R_ggml_rope_multi_back(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP c_ptr,
                            SEXP n_dims, SEXP sections, SEXP mode, SEXP n_ctx_orig,
                            SEXP freq_base, SEXP freq_scale, SEXP ext_factor,
                            SEXP attn_factor, SEXP beta_fast, SEXP beta_slow) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    struct ggml_tensor * c = c_ptr == R_NilValue ? NULL : (struct ggml_tensor *) R_ExternalPtrAddr(c_ptr);
    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }
    int sect[4] = {0, 0, 0, 0};
    if (sections != R_NilValue && length(sections) == 4) {
        int * s = INTEGER(sections);
        sect[0] = s[0]; sect[1] = s[1]; sect[2] = s[2]; sect[3] = s[3];
    }
    struct ggml_tensor * result = ggml_rope_multi_back(ctx, a, b, c,
        asInteger(n_dims), sect, asInteger(mode), asInteger(n_ctx_orig),
        (float)asReal(freq_base), (float)asReal(freq_scale), (float)asReal(ext_factor),
        (float)asReal(attn_factor), (float)asReal(beta_fast), (float)asReal(beta_slow));
    if (result == NULL) {
        error("Failed to create rope_multi_back operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Graph Construction & Introspection Functions
// ============================================================================

// Build backward graph for training
SEXP R_ggml_build_backward_expand(SEXP ctx_ptr, SEXP graph_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);
    if (ctx == NULL || graph == NULL) {
        error("Invalid pointer");
    }
    // ggml_build_backward_expand() asserts on both of these, and a failed
    // GGML_ASSERT aborts the R process rather than raising a condition. Check
    // them here so the caller gets an error naming the fix.
    if (ggml_graph_n_nodes(graph) == 0) {
        error("Cannot build a backward pass for an empty graph");
    }
    if (graph->grads == NULL || graph->grad_accs == NULL) {
        error("This graph carries no gradient storage. Build it with "
              "ggml_build_forward_expand_grads() rather than "
              "ggml_build_forward_expand().");
    }
    // ggml_build_backward_expand() also asserts that the graph holds at least
    // one parameter and one loss node. Both aborts are turned into errors here,
    // naming the call that is missing.
    {
        bool any_params = false;
        bool any_loss   = false;
        const int n = ggml_graph_n_nodes(graph);
        for (int i = 0; i < n; ++i) {
            struct ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->flags & GGML_TENSOR_FLAG_PARAM) any_params = true;
            if (node->flags & GGML_TENSOR_FLAG_LOSS)  any_loss   = true;
        }
        if (!any_params) {
            error("This graph has no trainable parameters. Mark them with "
                  "ggml_set_param() before building the graph.");
        }
        if (!any_loss) {
            error("This graph has no loss node. Mark the output with "
                  "ggml_set_loss() before building the graph.");
        }
    }
    ggml_build_backward_expand(ctx, graph, NULL);
    return R_NilValue;
}

// Add node to graph
SEXP R_ggml_graph_add_node(SEXP graph_ptr, SEXP tensor_ptr) {
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (graph == NULL || tensor == NULL) {
        error("Invalid pointer");
    }
    // ggmlR DIVERGENCE: mark the node for compute. Backends skip nodes without the
    // flag, and ggml_graph_add_node (C, as upstream) leaves it to the caller --
    // an R caller adding a node means it to run.
    if (tensor->op != GGML_OP_NONE) {
        tensor->flags |= GGML_TENSOR_FLAG_COMPUTE;
    }
    ggml_graph_add_node(graph, tensor);
    return R_NilValue;
}

// Clear graph
SEXP R_ggml_graph_clear(SEXP graph_ptr) {
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);
    if (graph == NULL) {
        error("Invalid graph pointer");
    }
    ggml_graph_clear(graph);
    return R_NilValue;
}

// Copy graph
SEXP R_ggml_graph_cpy(SEXP src_ptr, SEXP dst_ptr) {
    struct ggml_cgraph * src = (struct ggml_cgraph *) R_ExternalPtrAddr(src_ptr);
    struct ggml_cgraph * dst = (struct ggml_cgraph *) R_ExternalPtrAddr(dst_ptr);
    if (src == NULL || dst == NULL) {
        error("Invalid graph pointer");
    }
    ggml_graph_cpy(src, dst);
    return R_NilValue;
}

// Duplicate graph
SEXP R_ggml_graph_dup(SEXP ctx_ptr, SEXP graph_ptr, SEXP force_grads) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);
    if (ctx == NULL || graph == NULL) {
        error("Invalid pointer");
    }
    struct ggml_cgraph * result = ggml_graph_dup(ctx, graph, asLogical(force_grads));
    if (result == NULL) {
        error("Failed to duplicate graph");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Get gradient tensor from graph
SEXP R_ggml_graph_get_grad(SEXP graph_ptr, SEXP node_ptr) {
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);
    struct ggml_tensor * node = (struct ggml_tensor *) R_ExternalPtrAddr(node_ptr);
    if (graph == NULL || node == NULL) {
        error("Invalid pointer");
    }
    struct ggml_tensor * result = ggml_graph_get_grad(graph, node);
    if (result == NULL) {
        return R_NilValue;
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Get gradient accumulator from graph
SEXP R_ggml_graph_get_grad_acc(SEXP graph_ptr, SEXP node_ptr) {
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);
    struct ggml_tensor * node = (struct ggml_tensor *) R_ExternalPtrAddr(node_ptr);
    if (graph == NULL || node == NULL) {
        error("Invalid pointer");
    }
    struct ggml_tensor * result = ggml_graph_get_grad_acc(graph, node);
    if (result == NULL) {
        return R_NilValue;
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// Advanced Attention/Loss Functions
// ============================================================================

// Cross entropy loss
SEXP R_ggml_cross_entropy_loss(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    if (ctx == NULL || a == NULL || b == NULL) {
        error("Invalid pointer");
    }
    struct ggml_tensor * result = ggml_cross_entropy_loss(ctx, a, b);
    if (result == NULL) {
        error("Failed to create cross_entropy_loss operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Cross entropy loss backward
SEXP R_ggml_cross_entropy_loss_back(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP c_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    struct ggml_tensor * c = (struct ggml_tensor *) R_ExternalPtrAddr(c_ptr);
    if (ctx == NULL || a == NULL || b == NULL || c == NULL) {
        error("Invalid pointer");
    }
    struct ggml_tensor * result = ggml_cross_entropy_loss_back(ctx, a, b, c);
    if (result == NULL) {
        error("Failed to create cross_entropy_loss_back operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Generalised cross-entropy (ggmlR extension): sparse/dense labels, label
// smoothing, focal term, per-class alpha. alpha_ptr may be NULL.
SEXP R_ggml_cross_entropy_loss_ext(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP c_ptr,
                                   SEXP eps_sexp, SEXP gamma_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    struct ggml_tensor * c = Rf_isNull(c_ptr) ? NULL : (struct ggml_tensor *) R_ExternalPtrAddr(c_ptr);
    if (ctx == NULL || a == NULL || b == NULL || (!Rf_isNull(c_ptr) && c == NULL)) {
        error("Invalid pointer");
    }
    struct ggml_tensor * result = ggml_cross_entropy_loss_ext(ctx, a, b, c,
        (float) asReal(eps_sexp), (float) asReal(gamma_sexp));
    if (result == NULL) {
        error("Failed to create cross_entropy_loss_ext operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_cross_entropy_loss_ext_back(SEXP ctx_ptr, SEXP a_ptr, SEXP b_ptr, SEXP c_ptr,
                                        SEXP d_ptr, SEXP eps_sexp, SEXP gamma_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    struct ggml_tensor * c = Rf_isNull(c_ptr) ? NULL : (struct ggml_tensor *) R_ExternalPtrAddr(c_ptr);
    struct ggml_tensor * d = (struct ggml_tensor *) R_ExternalPtrAddr(d_ptr);
    if (ctx == NULL || a == NULL || b == NULL || d == NULL || (!Rf_isNull(c_ptr) && c == NULL)) {
        error("Invalid pointer");
    }
    struct ggml_tensor * result = ggml_cross_entropy_loss_ext_back(ctx, a, b, c, d,
        (float) asReal(eps_sexp), (float) asReal(gamma_sexp));
    if (result == NULL) {
        error("Failed to create cross_entropy_loss_ext_back operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Cumulative sum
SEXP R_ggml_cumsum(SEXP ctx_ptr, SEXP a_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }
    struct ggml_tensor * result = ggml_cumsum(ctx, a);
    if (result == NULL) {
        error("Failed to create cumsum operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Flash attention set precision
SEXP R_ggml_flash_attn_ext_set_prec(SEXP tensor_ptr, SEXP prec) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    ggml_flash_attn_ext_set_prec(tensor, (enum ggml_prec) asInteger(prec));
    return R_NilValue;
}

// Force the accumulation precision of a mul_mat result node. The Vulkan backend
// defaults to f16 accumulation; GGML_PREC_F32 (10) selects the f32 kernel, which
// matters when the matmul output feeds a precision-sensitive step (e.g. the
// Gram matrix behind kNN distances, where f16 reorders nearest neighbours).
SEXP R_ggml_mul_mat_set_prec(SEXP tensor_ptr, SEXP prec) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    ggml_mul_mat_set_prec(tensor, (enum ggml_prec) asInteger(prec));
    return R_NilValue;
}

// Set the precision of every matrix multiply in a built graph -- MUL_MAT and
// FLASH_ATTN_EXT, the two ops whose Vulkan kernels keep f16 tiles by default.
// Done on the graph rather than where each layer builds its multiply, so no
// layer can be missed. Returns the number of nodes changed.
SEXP R_ggml_graph_set_matmul_prec(SEXP graph_ptr, SEXP prec) {
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);
    if (graph == NULL) {
        error("Invalid graph pointer");
    }
    enum ggml_prec p = (enum ggml_prec) asInteger(prec);
    int n = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
        struct ggml_tensor * node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_MUL_MAT) {
            ggml_mul_mat_set_prec(node, p);
            n++;
        } else if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            ggml_flash_attn_ext_set_prec(node, p);
            n++;
        }
    }
    return ScalarInteger(n);
}

// ggmlR: mark every MUL_MAT / FLASH_ATTN_EXT reachable from `outputs` (a list of
// tensor pointers) with precision `prec`. For training graphs, which exist only
// as output tensors until ggml-opt builds gf/gb_grad/gb_opt: those graphs share
// these tensor objects (ggml_graph_dup copies node pointers), and the MUL_MAT
// backward emits OUT_PROD only, so marking the forward is enough.
//
// Iterative DFS (explicit stack; a deep functional model would overflow the C
// stack with recursion) with a visited set keyed by tensor pointer. All memory
// comes from R_alloc, which R releases on every exit path including errors.
// Idempotent: returns the number of matching nodes reached, each counted once,
// whether or not it was already marked.
typedef struct {
    const void ** slots;
    size_t        cap;   // power of two
    size_t        n;
} r_ptr_set;

static size_t r_ptr_set_slot(const r_ptr_set * s, const void * p) {
    uint64_t x = (uint64_t) (uintptr_t) p;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
    return (size_t) (x & (uint64_t) (s->cap - 1));
}

static void r_ptr_set_init(r_ptr_set * s, size_t cap) {
    s->cap   = cap;
    s->n     = 0;
    s->slots = (const void **) R_alloc(cap, sizeof(void *));
    memset(s->slots, 0, cap * sizeof(void *));
}

// Returns 1 if p was inserted, 0 if it was already there.
static int r_ptr_set_insert(r_ptr_set * s, const void * p) {
    if (2 * (s->n + 1) > s->cap) {
        r_ptr_set bigger;
        r_ptr_set_init(&bigger, s->cap * 2);
        for (size_t i = 0; i < s->cap; i++) {
            if (s->slots[i]) {
                size_t j = r_ptr_set_slot(&bigger, s->slots[i]);
                while (bigger.slots[j]) j = (j + 1) & (bigger.cap - 1);
                bigger.slots[j] = s->slots[i];
                bigger.n++;
            }
        }
        *s = bigger;
    }
    size_t i = r_ptr_set_slot(s, p);
    while (s->slots[i]) {
        if (s->slots[i] == p) return 0;
        i = (i + 1) & (s->cap - 1);
    }
    s->slots[i] = p;
    s->n++;
    return 1;
}

SEXP R_ggml_mark_matmul_prec(SEXP outputs, SEXP prec) {
    if (TYPEOF(outputs) != VECSXP) error("'outputs' must be a list of tensors");
    const enum ggml_prec p = (enum ggml_prec) asInteger(prec);

    r_ptr_set seen;
    r_ptr_set_init(&seen, 1024);
    size_t cap = 1024, top = 0;
    struct ggml_tensor ** stack = (struct ggml_tensor **) R_alloc(cap, sizeof(*stack));

    // Pushes t if it is new; grows the stack by doubling.
    #define R_MARK_PUSH(t) do {                                                   \
        struct ggml_tensor * t_ = (t);                                            \
        if (t_ && r_ptr_set_insert(&seen, t_)) {                                  \
            if (top == cap) {                                                     \
                struct ggml_tensor ** s2_ = (struct ggml_tensor **)               \
                    R_alloc(cap * 2, sizeof(*stack));                             \
                memcpy(s2_, stack, cap * sizeof(*stack));                         \
                stack = s2_; cap *= 2;                                            \
            }                                                                     \
            stack[top++] = t_;                                                    \
        }                                                                         \
    } while (0)

    for (R_xlen_t k = 0; k < XLENGTH(outputs); k++) {
        struct ggml_tensor * t = (struct ggml_tensor *)
            r_ptr_required(VECTOR_ELT(outputs, k), "output tensor");
        R_MARK_PUSH(t);
    }

    int n = 0;
    while (top > 0) {
        struct ggml_tensor * t = stack[--top];
        if (t->op == GGML_OP_MUL_MAT) {
            ggml_mul_mat_set_prec(t, p);
            n++;
        } else if (t->op == GGML_OP_FLASH_ATTN_EXT) {
            ggml_flash_attn_ext_set_prec(t, p);
            n++;
        }
        for (int i = 0; i < GGML_MAX_SRC; i++) R_MARK_PUSH(t->src[i]);
        R_MARK_PUSH(t->view_src);
    }
    #undef R_MARK_PUSH

    return ScalarInteger(n);
}

// Flash attention get precision
SEXP R_ggml_flash_attn_ext_get_prec(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    return ScalarInteger((int) ggml_flash_attn_ext_get_prec(tensor));
}

// Flash attention add sinks
SEXP R_ggml_flash_attn_ext_add_sinks(SEXP tensor_ptr, SEXP sinks_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    struct ggml_tensor * sinks = (struct ggml_tensor *) R_ExternalPtrAddr(sinks_ptr);
    if (tensor == NULL || sinks == NULL) {
        error("Invalid tensor pointer");
    }
    ggml_flash_attn_ext_add_sinks(tensor, sinks);
    return R_NilValue;
}

// Soft max add sinks
SEXP R_ggml_soft_max_add_sinks(SEXP tensor_ptr, SEXP sinks_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    struct ggml_tensor * sinks = (struct ggml_tensor *) R_ExternalPtrAddr(sinks_ptr);
    if (tensor == NULL || sinks == NULL) {
        error("Invalid tensor pointer");
    }
    ggml_soft_max_add_sinks(tensor, sinks);
    return R_NilValue;
}

// ============================================================================
// Graph Introspection Functions
// ============================================================================

// Finalizer: free the malloc'd cgraph copy when the external pointer is GC'd
static void r_ggml_graph_view_finalizer(SEXP ptr) {
    struct ggml_cgraph * view_copy = (struct ggml_cgraph *) R_ExternalPtrAddr(ptr);
    if (view_copy != NULL) {
        free(view_copy);
        R_ClearExternalPtr(ptr);
    }
}

// Create a view of a subgraph (nodes from i0 to i1)
// Note: ggml_graph_view returns struct by value, we allocate and copy
SEXP R_ggml_graph_view(SEXP graph_ptr, SEXP i0, SEXP i1) {
    struct ggml_cgraph * graph = (struct ggml_cgraph *) R_ExternalPtrAddr(graph_ptr);
    if (graph == NULL) {
        error("Invalid graph pointer");
    }

    int start = asInteger(i0);
    int end = asInteger(i1);

    // ggml_graph_view returns struct by value
    struct ggml_cgraph view = ggml_graph_view(graph, start, end);

    // Allocate memory for the view copy
    struct ggml_cgraph * view_copy = (struct ggml_cgraph *) malloc(sizeof(struct ggml_cgraph));
    if (view_copy == NULL) {
        error("Failed to allocate memory for graph view");
    }
    *view_copy = view;

    SEXP ptr = PROTECT(R_MakeExternalPtr(view_copy, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ptr, r_ggml_graph_view_finalizer, TRUE);
    UNPROTECT(1);
    return ptr;
}

// Check if operation can be done in-place
SEXP R_ggml_op_can_inplace(SEXP op_sexp) {
    enum ggml_op op = (enum ggml_op) asInteger(op_sexp);
    return ScalarLogical(ggml_op_can_inplace(op));
}

// Check if two tensors have the same layout (type, shape, strides)
// Note: ggml_are_same_layout is static inline in ggml-impl.h, we reimplement it
SEXP R_ggml_are_same_layout(SEXP a_ptr, SEXP b_ptr) {
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);
    struct ggml_tensor * b = (struct ggml_tensor *) R_ExternalPtrAddr(b_ptr);
    if (a == NULL || b == NULL) {
        error("Invalid tensor pointer");
    }

    // Check type
    if (a->type != b->type) {
        return ScalarLogical(FALSE);
    }

    // Check dimensions and strides
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (a->ne[i] != b->ne[i]) {
            return ScalarLogical(FALSE);
        }
        if (a->nb[i] != b->nb[i]) {
            return ScalarLogical(FALSE);
        }
    }

    return ScalarLogical(TRUE);
}

// ============================================================================
// Logging & Debugging Functions
// ============================================================================

// Static flag to track if R logging is enabled
static int r_log_enabled = 0;

// R-compatible log callback that redirects to R's message system
static void r_ggml_log_callback(enum ggml_log_level level, const char * text, void * user_data) {
    (void)user_data;
    if (text == NULL) return;

    switch (level) {
        case GGML_LOG_LEVEL_DEBUG:
            // Suppress debug messages (scheduler realloc, graph alloc, etc.)
            break;
        case GGML_LOG_LEVEL_INFO:
        case GGML_LOG_LEVEL_CONT:
            r_ggml_printf("%s", text);
            break;
        case GGML_LOG_LEVEL_WARN:
            r_ggml_fprintf(NULL, "Warning: %s", text);
            break;
        case GGML_LOG_LEVEL_ERROR:
            r_ggml_fprintf(NULL, "Error: %s", text);
            break;
        default:
            r_ggml_printf("%s", text);
            break;
    }
}

// Enable R-compatible logging
SEXP R_ggml_log_set_r(void) {
    ggml_log_set(r_ggml_log_callback, NULL);
    r_log_enabled = 1;
    return R_NilValue;
}

// Disable logging (set to NULL - stderr)
SEXP R_ggml_log_set_default(void) {
    ggml_log_set(NULL, NULL);
    r_log_enabled = 0;
    return R_NilValue;
}

// Check if R logging is enabled
SEXP R_ggml_log_is_r_enabled(void) {
    return ScalarLogical(r_log_enabled);
}

// Static flag for R abort handler
static int r_abort_enabled = 0;

/* Declared here rather than taken from r_ggml_compat.h: this file compiles
 * with -DR_GGML_IO_IMPL, which switches that header off entirely. */
extern void (*r_ggml_abort_hook)(void);
extern void (*r_ggml_unwind_hook)(void);

// R-compatible abort callback
static void r_ggml_abort_callback(const char * error_message) {
    /* Let anything that has been accumulating diagnostics print it first.
     * Rf_error longjmps, so this is the last point at which any code runs;
     * ggml reaches here through its own abort callback and never touches
     * abort(), which is why the hook has to be called from both places. */
    if (r_ggml_unwind_hook) r_ggml_unwind_hook();
    if (r_ggml_abort_hook) r_ggml_abort_hook();
    if (error_message != NULL) {
        Rf_error("GGML abort: %s", error_message);
    } else {
        Rf_error("GGML abort: unknown error");
    }
}

// Enable R-compatible abort handling
SEXP R_ggml_set_abort_callback_r(void) {
    ggml_set_abort_callback(r_ggml_abort_callback);
    r_abort_enabled = 1;
    return R_NilValue;
}

// Disable custom abort (restore default)
SEXP R_ggml_set_abort_callback_default(void) {
    ggml_set_abort_callback(NULL);
    r_abort_enabled = 0;
    return R_NilValue;
}

// Check if R abort handler is enabled
SEXP R_ggml_abort_is_r_enabled(void) {
    return ScalarLogical(r_abort_enabled);
}

// ============================================================================
// Tensor Op Params Functions
// ============================================================================

// Get op_params as raw bytes
SEXP R_ggml_get_op_params(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    size_t size = GGML_MAX_OP_PARAMS;
    SEXP result = PROTECT(allocVector(RAWSXP, size));
    memcpy(RAW(result), tensor->op_params, size);
    UNPROTECT(1);
    return result;
}

// Set op_params from raw bytes
SEXP R_ggml_set_op_params(SEXP tensor_ptr, SEXP params) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    if (TYPEOF(params) != RAWSXP) {
        error("params must be a raw vector");
    }

    size_t len = LENGTH(params);
    if (len > GGML_MAX_OP_PARAMS) {
        error("params too large (max %d bytes)", GGML_MAX_OP_PARAMS);
    }

    memset(tensor->op_params, 0, GGML_MAX_OP_PARAMS);
    memcpy(tensor->op_params, RAW(params), len);
    return R_NilValue;
}

// Get single int32 from op_params at index
SEXP R_ggml_get_op_params_i32(SEXP tensor_ptr, SEXP index) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    int idx = asInteger(index);
    int max_idx = GGML_MAX_OP_PARAMS / sizeof(int32_t);
    if (idx < 0 || idx >= max_idx) {
        error("Index out of range (0-%d)", max_idx - 1);
    }

    int32_t * params = (int32_t *)tensor->op_params;
    return ScalarInteger(params[idx]);
}

// Set single int32 in op_params at index
SEXP R_ggml_set_op_params_i32(SEXP tensor_ptr, SEXP index, SEXP value) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    int idx = asInteger(index);
    int max_idx = GGML_MAX_OP_PARAMS / sizeof(int32_t);
    if (idx < 0 || idx >= max_idx) {
        error("Index out of range (0-%d)", max_idx - 1);
    }

    int32_t * params = (int32_t *)tensor->op_params;
    params[idx] = asInteger(value);
    return R_NilValue;
}

// Get single float from op_params at index
SEXP R_ggml_get_op_params_f32(SEXP tensor_ptr, SEXP index) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    int idx = asInteger(index);
    int max_idx = GGML_MAX_OP_PARAMS / sizeof(float);
    if (idx < 0 || idx >= max_idx) {
        error("Index out of range (0-%d)", max_idx - 1);
    }

    float * params = (float *)tensor->op_params;
    return ScalarReal((double)params[idx]);
}

// Set single float in op_params at index
SEXP R_ggml_set_op_params_f32(SEXP tensor_ptr, SEXP index, SEXP value) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    int idx = asInteger(index);
    int max_idx = GGML_MAX_OP_PARAMS / sizeof(float);
    if (idx < 0 || idx >= max_idx) {
        error("Index out of range (0-%d)", max_idx - 1);
    }

    float * params = (float *)tensor->op_params;
    params[idx] = (float)asReal(value);
    return R_NilValue;
}

// ============================================================================
// Timestep Embedding (for Stable Diffusion)
// ============================================================================

SEXP R_ggml_timestep_embedding(SEXP ctx_ptr, SEXP a_ptr, SEXP dim_sexp, SEXP max_period_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * a = (struct ggml_tensor *) R_ExternalPtrAddr(a_ptr);

    if (ctx == NULL || a == NULL) {
        error("Invalid pointer");
    }

    int dim = asInteger(dim_sexp);
    int max_period = asInteger(max_period_sexp);

    struct ggml_tensor * result = ggml_timestep_embedding(ctx, a, dim, max_period);

    if (result == NULL) {
        error("Failed to create timestep_embedding operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ============================================================================
// CPU-side tensor data access (for sd2R / stable-diffusion port)
// ============================================================================

// Set single f32 value at [i0, i1, i2, i3] via direct memory access
SEXP R_ggml_set_f32_nd(SEXP tensor_ptr, SEXP i0_sexp, SEXP i1_sexp, SEXP i2_sexp, SEXP i3_sexp, SEXP value_sexp) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    if (tensor->data == NULL) {
        error("Tensor data is NULL");
    }
    int64_t i0 = (int64_t) asReal(i0_sexp);
    int64_t i1 = (int64_t) asReal(i1_sexp);
    int64_t i2 = (int64_t) asReal(i2_sexp);
    int64_t i3 = (int64_t) asReal(i3_sexp);
    float val = (float) asReal(value_sexp);
    *(float*)((char*)(tensor->data) + i3 * tensor->nb[3] + i2 * tensor->nb[2] + i1 * tensor->nb[1] + i0 * tensor->nb[0]) = val;
    return R_NilValue;
}

// Get single f32 value at [i0, i1, i2, i3] via direct memory access or backend
SEXP R_ggml_get_f32_nd(SEXP tensor_ptr, SEXP i0_sexp, SEXP i1_sexp, SEXP i2_sexp, SEXP i3_sexp) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    int64_t i0 = (int64_t) asReal(i0_sexp);
    int64_t i1 = (int64_t) asReal(i1_sexp);
    int64_t i2 = (int64_t) asReal(i2_sexp);
    int64_t i3 = (int64_t) asReal(i3_sexp);
    size_t offset = i3 * tensor->nb[3] + i2 * tensor->nb[2] + i1 * tensor->nb[1] + i0 * tensor->nb[0];
    float val;
    if (tensor->buffer != NULL) {
        ggml_backend_tensor_get(tensor, &val, offset, sizeof(float));
    } else {
        val = *(float*)((char*)(tensor->data) + offset);
    }
    return ScalarReal((double) val);
}

// Get single i32 value at [i0, i1, i2, i3] via direct memory access or backend
SEXP R_ggml_get_i32_nd(SEXP tensor_ptr, SEXP i0_sexp, SEXP i1_sexp, SEXP i2_sexp, SEXP i3_sexp) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    int64_t i0 = (int64_t) asReal(i0_sexp);
    int64_t i1 = (int64_t) asReal(i1_sexp);
    int64_t i2 = (int64_t) asReal(i2_sexp);
    int64_t i3 = (int64_t) asReal(i3_sexp);
    size_t offset = i3 * tensor->nb[3] + i2 * tensor->nb[2] + i1 * tensor->nb[1] + i0 * tensor->nb[0];
    int32_t val;
    if (tensor->buffer != NULL) {
        ggml_backend_tensor_get(tensor, &val, offset, sizeof(int32_t));
    } else {
        val = *(int32_t*)((char*)(tensor->data) + offset);
    }
    return ScalarInteger(val);
}

// Set single i32 value at [i0, i1, i2, i3] via direct memory access
SEXP R_ggml_set_i32_nd(SEXP tensor_ptr, SEXP i0_sexp, SEXP i1_sexp, SEXP i2_sexp, SEXP i3_sexp, SEXP value_sexp) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    if (tensor->data == NULL) {
        error("Tensor data is NULL");
    }
    int64_t i0 = (int64_t) asReal(i0_sexp);
    int64_t i1 = (int64_t) asReal(i1_sexp);
    int64_t i2 = (int64_t) asReal(i2_sexp);
    int64_t i3 = (int64_t) asReal(i3_sexp);
    int32_t val = asInteger(value_sexp);
    *(int32_t*)((char*)(tensor->data) + i3 * tensor->nb[3] + i2 * tensor->nb[2] + i1 * tensor->nb[1] + i0 * tensor->nb[0]) = val;
    return R_NilValue;
}

// Get tensor strides (nb) - needed for view operations
SEXP R_ggml_tensor_nb(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    SEXP result = PROTECT(allocVector(REALSXP, GGML_MAX_DIMS));
    double * r_data = REAL(result);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        r_data[i] = (double) tensor->nb[i];
    }
    UNPROTECT(1);
    return result;
}

// Backend tensor get and sync
SEXP R_ggml_backend_tensor_get_and_sync(SEXP backend_ptr, SEXP tensor_ptr, SEXP offset_sexp, SEXP size_sexp) {
    // backend = NULL is part of the documented contract (read straight from the
    // tensor, no async/sync round-trip), so it must be accepted, not crashed on.
    ggml_backend_t backend = (ggml_backend_t) r_ptr_or_null(backend_ptr, "backend");
    struct ggml_tensor * tensor = (struct ggml_tensor *) r_ptr_required(tensor_ptr, "tensor");

    size_t offset = (size_t) asReal(offset_sexp);
    size_t size = (size_t) asReal(size_sexp);

    SEXP result = PROTECT(allocVector(RAWSXP, size));
    void * data = RAW(result);

    if (backend != NULL) {
        ggml_backend_tensor_get_async(backend, tensor, data, offset, size);
        ggml_backend_synchronize(backend);
    } else {
        ggml_backend_tensor_get(tensor, data, offset, size);
    }

    UNPROTECT(1);
    return result;
}

// Get single f32 from backend tensor (first element)
SEXP R_ggml_backend_tensor_get_f32(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }

    float val;
    if (tensor->buffer != NULL) {
        ggml_backend_tensor_get(tensor, &val, 0, sizeof(float));
    } else if (tensor->data != NULL) {
        val = *(float *)(tensor->data);
    } else {
        error("Tensor has no data or buffer");
    }
    return ScalarReal((double) val);
}

// Count tensors in context
SEXP R_ggml_tensor_num(SEXP ctx_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    if (ctx == NULL) {
        error("Invalid context pointer");
    }
    size_t count = 0;
    struct ggml_tensor * t = ggml_get_first_tensor(ctx);
    while (t != NULL) {
        count++;
        t = ggml_get_next_tensor(ctx, t);
    }
    return ScalarReal((double) count);
}

// Get tensor data pointer offset (for raw data access)
SEXP R_ggml_tensor_data_ptr(SEXP tensor_ptr) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    return R_MakeExternalPtr(tensor->data, R_NilValue, R_NilValue);
}

// Copy tensor data from src to dst (direct memcpy for same-shape tensors)
SEXP R_ggml_tensor_copy(SEXP dst_ptr, SEXP src_ptr) {
    struct ggml_tensor * dst = (struct ggml_tensor *) R_ExternalPtrAddr(dst_ptr);
    struct ggml_tensor * src = (struct ggml_tensor *) R_ExternalPtrAddr(src_ptr);
    if (dst == NULL || src == NULL) {
        error("Invalid tensor pointer");
    }
    size_t nbytes = ggml_nbytes(src);
    if (ggml_nbytes(dst) != nbytes) {
        error("Tensor sizes don't match: dst=%zu, src=%zu", ggml_nbytes(dst), nbytes);
    }
    memcpy(dst->data, src->data, nbytes);
    return R_NilValue;
}

// Set all elements of f32 tensor to a single value
SEXP R_ggml_tensor_set_f32_scalar(SEXP tensor_ptr, SEXP value_sexp) {
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (tensor == NULL) {
        error("Invalid tensor pointer");
    }
    float val = (float) asReal(value_sexp);
    int64_t n = ggml_nelements(tensor);
    float * data = (float *) tensor->data;
    for (int64_t i = 0; i < n; i++) {
        data[i] = val;
    }
    return R_NilValue;
}

// Get first tensor from context
SEXP R_ggml_get_first_tensor(SEXP ctx_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    if (ctx == NULL) {
        error("Invalid context pointer");
    }
    struct ggml_tensor * t = ggml_get_first_tensor(ctx);
    if (t == NULL) {
        return R_NilValue;
    }
    return R_MakeExternalPtr(t, R_NilValue, R_NilValue);
}

// Get next tensor from context
SEXP R_ggml_get_next_tensor(SEXP ctx_ptr, SEXP tensor_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor * tensor = (struct ggml_tensor *) R_ExternalPtrAddr(tensor_ptr);
    if (ctx == NULL || tensor == NULL) {
        error("Invalid pointer");
    }
    struct ggml_tensor * t = ggml_get_next_tensor(ctx, tensor);
    if (t == NULL) {
        return R_NilValue;
    }
    return R_MakeExternalPtr(t, R_NilValue, R_NilValue);
}

// ============================================================================
// State-space models (Mamba) and RWKV-family recurrences
//
// These ops share an unusual output convention: each returns ONE tensor with
// the sequence output and the final recurrent state concatenated, so a caller
// that wants either half has to slice it. The R layer exposes the raw ops as
// they are, plus view helpers (see ggml_ssm_scan_output() and friends) that do
// the offset arithmetic, since getting it wrong reads the state as output.
//
// None of these have a backward pass in ggml, so they are inference-only.
// ============================================================================

// State-space convolution (Mamba).
// sx: [d_conv - 1 + n_t, d_inner, n_s], c: [d_conv, d_inner]
// result: [d_inner, n_t, n_s]
SEXP R_ggml_ssm_conv(SEXP ctx_ptr, SEXP sx_ptr, SEXP c_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * sx = (struct ggml_tensor *) r_ptr_required(sx_ptr, "sx tensor");
    struct ggml_tensor * c  = (struct ggml_tensor *) r_ptr_required(c_ptr,  "c tensor");

    struct ggml_tensor * result = ggml_ssm_conv(ctx, sx, c);
    if (result == NULL) {
        error("Failed to create ssm_conv operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Backward pass for ssm_conv (ggmlR extension).
// Returns one flat tensor holding both input gradients: [d_sx | d_c].
// Exposed mainly so the gradient can be checked against a numeric one from R;
// ordinary training reaches it through ggml_build_backward_expand().
// Backward pass for rwkv_wkv7 (ggmlR extension).
// Packs [d_r | d_w | d_k | d_v | d_a | d_b | d_state].
SEXP R_ggml_rwkv_wkv7_back(SEXP ctx_ptr, SEXP r_ptr, SEXP w_ptr, SEXP k_ptr,
                           SEXP v_ptr, SEXP a_ptr, SEXP b_ptr, SEXP state_ptr,
                           SEXP grad_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * r     = (struct ggml_tensor *) r_ptr_required(r_ptr,     "r tensor");
    struct ggml_tensor * w     = (struct ggml_tensor *) r_ptr_required(w_ptr,     "w tensor");
    struct ggml_tensor * k     = (struct ggml_tensor *) r_ptr_required(k_ptr,     "k tensor");
    struct ggml_tensor * v     = (struct ggml_tensor *) r_ptr_required(v_ptr,     "v tensor");
    struct ggml_tensor * a     = (struct ggml_tensor *) r_ptr_required(a_ptr,     "a tensor");
    struct ggml_tensor * b     = (struct ggml_tensor *) r_ptr_required(b_ptr,     "b tensor");
    struct ggml_tensor * state = (struct ggml_tensor *) r_ptr_required(state_ptr, "state tensor");
    struct ggml_tensor * grad  = (struct ggml_tensor *) r_ptr_required(grad_ptr,  "grad tensor");

    struct ggml_tensor * result = ggml_rwkv_wkv7_back(ctx, r, w, k, v, a, b, state, grad);
    if (result == NULL) {
        error("Failed to create rwkv_wkv7_back operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Backward pass for gated_linear_attn (ggmlR extension).
// Packs [d_k | d_v | d_q | d_g | d_state].
SEXP R_ggml_gated_linear_attn_back(SEXP ctx_ptr, SEXP k_ptr, SEXP v_ptr, SEXP q_ptr,
                                   SEXP g_ptr, SEXP state_ptr, SEXP grad_ptr,
                                   SEXP scale_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * k     = (struct ggml_tensor *) r_ptr_required(k_ptr,     "k tensor");
    struct ggml_tensor * v     = (struct ggml_tensor *) r_ptr_required(v_ptr,     "v tensor");
    struct ggml_tensor * q     = (struct ggml_tensor *) r_ptr_required(q_ptr,     "q tensor");
    struct ggml_tensor * g     = (struct ggml_tensor *) r_ptr_required(g_ptr,     "g tensor");
    struct ggml_tensor * state = (struct ggml_tensor *) r_ptr_required(state_ptr, "state tensor");
    struct ggml_tensor * grad  = (struct ggml_tensor *) r_ptr_required(grad_ptr,  "grad tensor");
    float scale = (float) asReal(scale_sexp);

    struct ggml_tensor * result = ggml_gated_linear_attn_back(ctx, k, v, q, g, state, grad, scale);
    if (result == NULL) {
        error("Failed to create gated_linear_attn_back operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Backward pass for rwkv_wkv6 (ggmlR extension).
// Packs [d_k | d_v | d_r | d_tf | d_td | d_state].
SEXP R_ggml_rwkv_wkv6_back(SEXP ctx_ptr, SEXP k_ptr, SEXP v_ptr, SEXP r_ptr,
                           SEXP tf_ptr, SEXP td_ptr, SEXP state_ptr, SEXP grad_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * k     = (struct ggml_tensor *) r_ptr_required(k_ptr,     "k tensor");
    struct ggml_tensor * v     = (struct ggml_tensor *) r_ptr_required(v_ptr,     "v tensor");
    struct ggml_tensor * r     = (struct ggml_tensor *) r_ptr_required(r_ptr,     "r tensor");
    struct ggml_tensor * tf    = (struct ggml_tensor *) r_ptr_required(tf_ptr,    "tf tensor");
    struct ggml_tensor * td    = (struct ggml_tensor *) r_ptr_required(td_ptr,    "td tensor");
    struct ggml_tensor * state = (struct ggml_tensor *) r_ptr_required(state_ptr, "state tensor");
    struct ggml_tensor * grad  = (struct ggml_tensor *) r_ptr_required(grad_ptr,  "grad tensor");

    struct ggml_tensor * result = ggml_rwkv_wkv6_back(ctx, k, v, r, tf, td, state, grad);
    if (result == NULL) {
        error("Failed to create rwkv_wkv6_back operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Backward pass for ssm_scan (ggmlR extension).
// Returns all six input gradients packed: [d_s | d_x | d_dt | d_A | d_B | d_C].
SEXP R_ggml_ssm_scan_back(SEXP ctx_ptr, SEXP s_ptr, SEXP x_ptr, SEXP dt_ptr,
                          SEXP A_ptr, SEXP B_ptr, SEXP C_ptr, SEXP ids_ptr,
                          SEXP grad_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * s    = (struct ggml_tensor *) r_ptr_required(s_ptr,    "s tensor");
    struct ggml_tensor * x    = (struct ggml_tensor *) r_ptr_required(x_ptr,    "x tensor");
    struct ggml_tensor * dt   = (struct ggml_tensor *) r_ptr_required(dt_ptr,   "dt tensor");
    struct ggml_tensor * A    = (struct ggml_tensor *) r_ptr_required(A_ptr,    "A tensor");
    struct ggml_tensor * B    = (struct ggml_tensor *) r_ptr_required(B_ptr,    "B tensor");
    struct ggml_tensor * C    = (struct ggml_tensor *) r_ptr_required(C_ptr,    "C tensor");
    struct ggml_tensor * ids  = (struct ggml_tensor *) r_ptr_required(ids_ptr,  "ids tensor");
    struct ggml_tensor * grad = (struct ggml_tensor *) r_ptr_required(grad_ptr, "grad tensor");

    struct ggml_tensor * result = ggml_ssm_scan_back(ctx, s, x, dt, A, B, C, ids, grad);
    if (result == NULL) {
        error("Failed to create ssm_scan_back operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

SEXP R_ggml_ssm_conv_back(SEXP ctx_ptr, SEXP sx_ptr, SEXP c_ptr, SEXP grad_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * sx   = (struct ggml_tensor *) r_ptr_required(sx_ptr,   "sx tensor");
    struct ggml_tensor * c    = (struct ggml_tensor *) r_ptr_required(c_ptr,    "c tensor");
    struct ggml_tensor * grad = (struct ggml_tensor *) r_ptr_required(grad_ptr, "grad tensor");

    struct ggml_tensor * result = ggml_ssm_conv_back(ctx, sx, c, grad);
    if (result == NULL) {
        error("Failed to create ssm_conv_back operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Selective state-space scan (Mamba / Mamba-2).
// s: [d_state, head_dim, n_head, n_seqs_total], x: [head_dim, n_head, n_seq_tokens, n_seqs]
// dt: [n_head, n_seq_tokens, n_seqs], A: [1 or d_state, n_head]
// B, C: [d_state, n_group, n_seq_tokens, n_seqs], ids: [n_seqs] I32
// result: flat, ggml_nelements(x) + d_state*head_dim*n_head*n_seqs elements --
// the outputs followed by the final states.
SEXP R_ggml_ssm_scan(SEXP ctx_ptr, SEXP s_ptr, SEXP x_ptr, SEXP dt_ptr,
                     SEXP A_ptr, SEXP B_ptr, SEXP C_ptr, SEXP ids_ptr, SEXP K_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * s   = (struct ggml_tensor *) r_ptr_required(s_ptr,   "s tensor");
    struct ggml_tensor * x   = (struct ggml_tensor *) r_ptr_required(x_ptr,   "x tensor");
    struct ggml_tensor * dt  = (struct ggml_tensor *) r_ptr_required(dt_ptr,  "dt tensor");
    struct ggml_tensor * A   = (struct ggml_tensor *) r_ptr_required(A_ptr,   "A tensor");
    struct ggml_tensor * B   = (struct ggml_tensor *) r_ptr_required(B_ptr,   "B tensor");
    struct ggml_tensor * C   = (struct ggml_tensor *) r_ptr_required(C_ptr,   "C tensor");
    struct ggml_tensor * ids = (struct ggml_tensor *) r_ptr_required(ids_ptr, "ids tensor");
    const int K = asInteger(K_sexp);
    if (K == NA_INTEGER || K < 1) {
        error("K must be a positive integer");
    }
    // Mamba-1 (A has d_state rows) keeps the final state only
    if (K > 1 && A->ne[0] != 1) {
        error("K > 1 needs a Mamba-2 A ([1, n_head]); Mamba-1 keeps the final state only");
    }

    struct ggml_tensor * result = ggml_ssm_scan_ext(ctx, s, x, dt, A, B, C, ids, K);
    if (result == NULL) {
        error("Failed to create ssm_scan operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Gated delta net (Qwen3-Next / Kimi linear attention).
// q, k: [S_k, H_k, n_tokens, n_seqs], v: [S_v, H_v, n_tokens, n_seqs], S_k == S_v
// g: [1 or S_v, H_v, n_tokens, n_seqs], beta: [1, H_v, n_tokens, n_seqs]
// state: S_v*S_v*H_v*n_seqs elements (s0)
// result: [S_v*H_v, n_tokens*n_seqs + K*S_v*n_seqs] -- outputs then K state snapshots.
// The builder only GGML_ASSERTs, which would take R down, so the contract is
// checked here first.
SEXP R_ggml_gated_delta_net(SEXP ctx_ptr, SEXP q_ptr, SEXP k_ptr, SEXP v_ptr,
                            SEXP g_ptr, SEXP beta_ptr, SEXP state_ptr, SEXP K_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * q     = (struct ggml_tensor *) r_ptr_required(q_ptr,     "q tensor");
    struct ggml_tensor * k     = (struct ggml_tensor *) r_ptr_required(k_ptr,     "k tensor");
    struct ggml_tensor * v     = (struct ggml_tensor *) r_ptr_required(v_ptr,     "v tensor");
    struct ggml_tensor * g     = (struct ggml_tensor *) r_ptr_required(g_ptr,     "g tensor");
    struct ggml_tensor * beta  = (struct ggml_tensor *) r_ptr_required(beta_ptr,  "beta tensor");
    struct ggml_tensor * state = (struct ggml_tensor *) r_ptr_required(state_ptr, "state tensor");
    const int K = asInteger(K_sexp);
    if (K == NA_INTEGER || K < 1) {
        error("K must be a positive integer");
    }

    struct ggml_tensor * all[6] = { q, k, v, g, beta, state };
    const char * names[6] = { "q", "k", "v", "g", "beta", "state" };
    for (int i = 0; i < 6; i++) {
        if (all[i]->type != GGML_TYPE_F32) {
            error("gated_delta_net: %s must be F32", names[i]);
        }
        if (all[i]->ne[4] != 1) {
            error("gated_delta_net: %s must be at most 4D", names[i]);
        }
    }
    if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(k) || !ggml_is_contiguous_rows(v)) {
        error("gated_delta_net: q, k and v need contiguous rows");
    }
    if (!ggml_is_contiguous(g) || !ggml_is_contiguous(beta) || !ggml_is_contiguous(state)) {
        error("gated_delta_net: g, beta and state must be contiguous");
    }

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];
    if (q->ne[0] != S_v || k->ne[0] != S_v) {
        error("gated_delta_net: q and k need S_k == S_v (%lld)", (long long) S_v);
    }
    if (!ggml_are_same_shape(q, k) || q->ne[1] < 1 || H_v % q->ne[1] != 0 ||
        q->ne[2] != v->ne[2] || q->ne[3] != v->ne[3]) {
        error("gated_delta_net: q, k must be [S_v, H_k, n_tokens, n_seqs] with H_v %% H_k == 0");
    }
    if ((g->ne[0] != 1 && g->ne[0] != S_v) || g->ne[1] != H_v || g->ne[2] != v->ne[2] || g->ne[3] != v->ne[3]) {
        error("gated_delta_net: g must be [1 or S_v, H_v, n_tokens, n_seqs]");
    }
    if (beta->ne[0] != 1 || beta->ne[1] != H_v || beta->ne[2] != v->ne[2] || beta->ne[3] != v->ne[3]) {
        error("gated_delta_net: beta must be [1, H_v, n_tokens, n_seqs]");
    }
    if (ggml_nelements(state) != S_v * S_v * H_v * v->ne[3]) {
        error("gated_delta_net: state must hold S_v * S_v * H_v * n_seqs elements");
    }

    struct ggml_tensor * result = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, K);
    if (result == NULL) {
        error("Failed to create gated_delta_net operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// RWKV-6 WKV recurrence.
// k, v, r, td: [S, H, n_tokens], tf: [S, H], state: [S*S*H, n_seqs]
// result: [S*H, n_tokens + S*n_seqs] -- outputs then the final state.
SEXP R_ggml_rwkv_wkv6(SEXP ctx_ptr, SEXP k_ptr, SEXP v_ptr, SEXP r_ptr,
                      SEXP tf_ptr, SEXP td_ptr, SEXP state_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * k     = (struct ggml_tensor *) r_ptr_required(k_ptr,     "k tensor");
    struct ggml_tensor * v     = (struct ggml_tensor *) r_ptr_required(v_ptr,     "v tensor");
    struct ggml_tensor * r     = (struct ggml_tensor *) r_ptr_required(r_ptr,     "r tensor");
    struct ggml_tensor * tf    = (struct ggml_tensor *) r_ptr_required(tf_ptr,    "tf tensor");
    struct ggml_tensor * td    = (struct ggml_tensor *) r_ptr_required(td_ptr,    "td tensor");
    struct ggml_tensor * state = (struct ggml_tensor *) r_ptr_required(state_ptr, "state tensor");

    struct ggml_tensor * result = ggml_rwkv_wkv6(ctx, k, v, r, tf, td, state);
    if (result == NULL) {
        error("Failed to create rwkv_wkv6 operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// RWKV-7 WKV recurrence.
// r, w, k, v, a, b: [S, H, n_tokens], state: [S*S*H, n_seqs]
// result: [S*H, n_tokens + S*n_seqs] -- outputs then the final state.
SEXP R_ggml_rwkv_wkv7(SEXP ctx_ptr, SEXP r_ptr, SEXP w_ptr, SEXP k_ptr,
                      SEXP v_ptr, SEXP a_ptr, SEXP b_ptr, SEXP state_ptr) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * r     = (struct ggml_tensor *) r_ptr_required(r_ptr,     "r tensor");
    struct ggml_tensor * w     = (struct ggml_tensor *) r_ptr_required(w_ptr,     "w tensor");
    struct ggml_tensor * k     = (struct ggml_tensor *) r_ptr_required(k_ptr,     "k tensor");
    struct ggml_tensor * v     = (struct ggml_tensor *) r_ptr_required(v_ptr,     "v tensor");
    struct ggml_tensor * a     = (struct ggml_tensor *) r_ptr_required(a_ptr,     "a tensor");
    struct ggml_tensor * b     = (struct ggml_tensor *) r_ptr_required(b_ptr,     "b tensor");
    struct ggml_tensor * state = (struct ggml_tensor *) r_ptr_required(state_ptr, "state tensor");

    struct ggml_tensor * result = ggml_rwkv_wkv7(ctx, r, w, k, v, a, b, state);
    if (result == NULL) {
        error("Failed to create rwkv_wkv7 operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// Gated linear attention (GLA).
// k, v, q, g: [S, H, n_tokens], state: [S*S*H, n_seqs], scale: scalar
// result: [S*H, n_tokens + S*n_seqs] -- outputs then the final state.
SEXP R_ggml_gated_linear_attn(SEXP ctx_ptr, SEXP k_ptr, SEXP v_ptr, SEXP q_ptr,
                              SEXP g_ptr, SEXP state_ptr, SEXP scale_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) r_ptr_required(ctx_ptr, "context");
    struct ggml_tensor * k     = (struct ggml_tensor *) r_ptr_required(k_ptr,     "k tensor");
    struct ggml_tensor * v     = (struct ggml_tensor *) r_ptr_required(v_ptr,     "v tensor");
    struct ggml_tensor * q     = (struct ggml_tensor *) r_ptr_required(q_ptr,     "q tensor");
    struct ggml_tensor * g     = (struct ggml_tensor *) r_ptr_required(g_ptr,     "g tensor");
    struct ggml_tensor * state = (struct ggml_tensor *) r_ptr_required(state_ptr, "state tensor");
    float scale = (float) asReal(scale_sexp);

    struct ggml_tensor * result = ggml_gated_linear_attn(ctx, k, v, q, g, state, scale);
    if (result == NULL) {
        error("Failed to create gated_linear_attn operation");
    }
    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}

// ggml 0.27 DeepSeek V4 hyper-connections and DSA lightning indexer. The
// builders GGML_ASSERT their shape and type rules, which would abort the R
// session -- they are checked here first and raised as R errors.

static struct ggml_tensor * r_dsv4_tensor(SEXP p, const char * what) {
    struct ggml_tensor * t = (struct ggml_tensor *) R_ExternalPtrAddr(p);
    if (t == NULL) error("%s: invalid tensor pointer", what);
    return t;
}

static void r_dsv4_check(int ok, const char * fn, const char * msg) {
    if (!ok) error("%s: %s", fn, msg);
}

SEXP R_ggml_lightning_indexer(SEXP ctx_ptr, SEXP q_ptr, SEXP k_ptr, SEXP w_ptr, SEXP m_ptr) {
    const char * fn = "ggml_lightning_indexer";
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    if (ctx == NULL) error("%s: invalid context pointer", fn);
    struct ggml_tensor * q = r_dsv4_tensor(q_ptr, fn);
    struct ggml_tensor * k = r_dsv4_tensor(k_ptr, fn);
    struct ggml_tensor * w = r_dsv4_tensor(w_ptr, fn);
    struct ggml_tensor * m = r_dsv4_tensor(m_ptr, fn);

    r_dsv4_check(q->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32, fn, "q and weights must be F32");
    r_dsv4_check(m->type == GGML_TYPE_F16, fn, "mask must be F16");
    r_dsv4_check(q->ne[0] == k->ne[0], fn, "q and k must share ne[0] (n_embd_idx)");
    r_dsv4_check(m->ne[0] == k->ne[2], fn, "mask ne[0] must equal k ne[2] (n_kv)");
    r_dsv4_check(q->ne[1] == w->ne[0], fn, "weights ne[0] must equal q ne[1] (n_head_idx)");
    r_dsv4_check(k->ne[1] == 1, fn, "k ne[1] must be 1");
    r_dsv4_check(m->ne[1] == q->ne[2] && q->ne[2] == w->ne[1], fn, "mask ne[1] and weights ne[1] must equal q ne[2] (n_batch)");
    r_dsv4_check(w->ne[2] == 1 && m->ne[2] == 1, fn, "weights and mask ne[2] must be 1");
    r_dsv4_check(q->ne[3] == k->ne[3] && k->ne[3] == w->ne[3], fn, "q, k and weights must share ne[3]");
    r_dsv4_check(m->ne[3] > 0 && w->ne[3] % m->ne[3] == 0, fn, "ne[3] must be a multiple of mask ne[3]");
    r_dsv4_check(q->ne[4] == 1 && k->ne[4] == 1 && w->ne[4] == 1 && m->ne[4] == 1, fn, "tensors must be at most 4D");

    return R_MakeExternalPtr(ggml_lightning_indexer(ctx, q, k, w, m), R_NilValue, R_NilValue);
}

SEXP R_ggml_dsv4_hc_comb(SEXP ctx_ptr, SEXP mixes_ptr, SEXP scale_ptr, SEXP base_ptr, SEXP eps_sexp, SEXP n_iter_sexp) {
    const char * fn = "ggml_dsv4_hc_comb";
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    if (ctx == NULL) error("%s: invalid context pointer", fn);
    struct ggml_tensor * mixes = r_dsv4_tensor(mixes_ptr, fn);
    struct ggml_tensor * scale = r_dsv4_tensor(scale_ptr, fn);
    struct ggml_tensor * base  = r_dsv4_tensor(base_ptr, fn);
    const int n_iter = asInteger(n_iter_sexp);

    r_dsv4_check(mixes->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32 && base->type == GGML_TYPE_F32, fn, "all inputs must be F32");
    r_dsv4_check(n_iter != NA_INTEGER && n_iter > 0, fn, "n_iter must be a positive integer");
    r_dsv4_check(mixes->ne[0] == 24, fn, "mixes ne[0] must be (2 + hc) * hc with hc = 4, i.e. 24");
    r_dsv4_check(ggml_nrows(mixes) == mixes->ne[1], fn, "mixes must be 2D [24, n_tokens]");
    r_dsv4_check(scale->ne[0] >= 3 && ggml_nelements(scale) == scale->ne[0], fn, "scale must be a vector of length >= 3");
    r_dsv4_check(base->ne[0] == 24 && ggml_nelements(base) == 24, fn, "base must be a vector of length 24");

    return R_MakeExternalPtr(ggml_dsv4_hc_comb(ctx, mixes, scale, base, (float) asReal(eps_sexp), n_iter),
                             R_NilValue, R_NilValue);
}

SEXP R_ggml_dsv4_hc_pre(SEXP ctx_ptr, SEXP x_ptr, SEXP w_ptr, SEXP scale_sexp, SEXP gated_sexp) {
    const char * fn = "ggml_dsv4_hc_pre";
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    if (ctx == NULL) error("%s: invalid context pointer", fn);
    struct ggml_tensor * x = r_dsv4_tensor(x_ptr, fn);
    struct ggml_tensor * w = r_dsv4_tensor(w_ptr, fn);
    const int gated = asLogical(gated_sexp) == TRUE;

    r_dsv4_check(x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32, fn, "inputs must be F32");
    r_dsv4_check(x->ne[1] > 0 && x->ne[3] == 1 && x->ne[4] == 1, fn, "x must be 3D [n_embd, hc, n_tokens]");
    if (gated) {
        r_dsv4_check(w->ne[0] == x->ne[0] && w->ne[1] == x->ne[1] && w->ne[2] == x->ne[2], fn, "gate must have the shape of x");
    } else {
        r_dsv4_check(w->ne[0] == x->ne[1] && w->ne[1] == x->ne[2] && w->ne[2] == 1, fn, "weights must be [hc, n_tokens]");
    }
    r_dsv4_check(w->ne[3] == 1 && w->ne[4] == 1, fn, "weights must be at most 3D");

    struct ggml_tensor * r = gated ? ggml_dsv4_hc_pre_gated(ctx, x, w, (float) asReal(scale_sexp))
                                   : ggml_dsv4_hc_pre(ctx, x, w);
    return R_MakeExternalPtr(r, R_NilValue, R_NilValue);
}

SEXP R_ggml_dsv4_hc_post(SEXP ctx_ptr, SEXP x_ptr, SEXP res_ptr, SEXP post_ptr, SEXP comb_ptr) {
    const char * fn = "ggml_dsv4_hc_post";
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    if (ctx == NULL) error("%s: invalid context pointer", fn);
    struct ggml_tensor * x    = r_dsv4_tensor(x_ptr, fn);
    struct ggml_tensor * res  = r_dsv4_tensor(res_ptr, fn);
    struct ggml_tensor * post = r_dsv4_tensor(post_ptr, fn);
    struct ggml_tensor * comb = comb_ptr == R_NilValue ? NULL : r_dsv4_tensor(comb_ptr, fn);

    r_dsv4_check(x->type == GGML_TYPE_F32 && res->type == GGML_TYPE_F32 && post->type == GGML_TYPE_F32, fn, "inputs must be F32");
    const int64_t n_embd = x->ne[0], n_tokens = x->ne[1], hc = res->ne[1];
    r_dsv4_check(hc > 0 && x->ne[2] == 1 && x->ne[3] == 1 && x->ne[4] == 1, fn, "x must be 2D [n_embd, n_tokens]");
    r_dsv4_check(res->ne[0] == n_embd && res->ne[2] == n_tokens && res->ne[3] == 1 && res->ne[4] == 1, fn, "residual must be [n_embd, hc, n_tokens]");
    r_dsv4_check(post->ne[0] == hc && post->ne[1] == n_tokens && post->ne[2] == 1 && post->ne[3] == 1 && post->ne[4] == 1, fn, "post must be [hc, n_tokens]");
    if (comb) {
        r_dsv4_check(comb->type == GGML_TYPE_F32 && comb->ne[0] == hc && comb->ne[1] == hc && comb->ne[2] == n_tokens &&
                     comb->ne[3] == 1 && comb->ne[4] == 1, fn, "comb must be F32 [hc, hc, n_tokens]");
    }

    return R_MakeExternalPtr(ggml_dsv4_hc_post(ctx, x, res, post, comb), R_NilValue, R_NilValue);
}

// ggmlR: the numbers of GGML_OP_RAND on the host, without a backend or a graph:
// the CPU kernel's own loop (ggml-cpu/ops-elemwise.cpp). key: two numbers, taken
// as f32 bit patterns like the key tensor of ggml_rand(); returns n doubles.
void ggml_rand_fill_f32(float * out, int64_t i0, int64_t i1, uint32_t k0, uint32_t k1,
                        int32_t dist, uint32_t stream);

SEXP R_ggml_rand_host(SEXP key_sexp, SEXP dist_sexp, SEXP stream_sexp, SEXP n_sexp) {
    if (!isReal(key_sexp) || LENGTH(key_sexp) < 2) {
        error("ggml_rand: key must be two numbers");
    }
    const int dist   = asInteger(dist_sexp);
    const int stream = asInteger(stream_sexp);
    const double nd  = asReal(n_sexp);
    if (dist < 0 || dist > 2) {
        error("ggml_rand: unknown distribution");
    }
    if (stream == NA_INTEGER || stream < 0) {
        error("ggml_rand: stream must be a non-negative integer");
    }
    // the counter is 32 bits of element index
    if (!R_FINITE(nd) || nd < 1 || nd != floor(nd) || nd > 4294967295.0) {
        error("ggml_rand: the number of elements must be a positive whole number below 2^32");
    }
    const R_xlen_t n = (R_xlen_t) nd;
    const float kf[2] = { (float) REAL(key_sexp)[0], (float) REAL(key_sexp)[1] };
    uint32_t k[2];
    memcpy(k, kf, sizeof(k));

    float * buf = (float *) R_alloc((size_t) n, sizeof(float));
    ggml_rand_fill_f32(buf, 0, (int64_t) n, k[0], k[1], dist, (uint32_t) stream);
    SEXP res = PROTECT(allocVector(REALSXP, n));
    double * out = REAL(res);
    for (R_xlen_t i = 0; i < n; i++) {
        out[i] = (double) buf[i];
    }
    UNPROTECT(1);
    return res;
}

// ggmlR: counter-based random numbers, see ggml_rand() in ggml.h.
// key: F32 tensor with >= 2 elements; dist: 0 uniform, 1 Gumbel, 2 normal.
SEXP R_ggml_rand(SEXP ctx_ptr, SEXP key_ptr, SEXP dist_sexp, SEXP stream_sexp, SEXP dims_sexp) {
    struct ggml_context * ctx = (struct ggml_context *) R_ExternalPtrAddr(ctx_ptr);
    struct ggml_tensor  * key = (struct ggml_tensor *) R_ExternalPtrAddr(key_ptr);
    if (ctx == NULL || key == NULL) {
        error("Invalid pointer");
    }
    if (key->type != GGML_TYPE_F32) {
        error("ggml_rand: key must be an F32 tensor");
    }
    if (!ggml_is_contiguous(key) || ggml_nelements(key) < 2) {
        error("ggml_rand: key must be contiguous with at least 2 elements");
    }

    const int dist   = asInteger(dist_sexp);
    const int stream = asInteger(stream_sexp);
    if (dist < 0 || dist > 2) {
        error("ggml_rand: unknown distribution");
    }
    if (stream == NA_INTEGER || stream < 0) {
        error("ggml_rand: stream must be a non-negative integer");
    }

    const int n_dims = LENGTH(dims_sexp);
    if (n_dims < 1 || n_dims > 4) {
        error("ggml_rand: dims must have 1 to 4 entries");
    }
    int64_t ne[4] = {1, 1, 1, 1};
    double total = 1.0;
    for (int i = 0; i < n_dims; i++) {
        const double d = REAL(dims_sexp)[i];
        if (!R_FINITE(d) || d < 1 || d != floor(d)) {
            error("ggml_rand: dims must be positive whole numbers");
        }
        ne[i] = (int64_t) d;
        total *= d;
    }
    if (total > 4294967295.0) {
        error("ggml_rand: at most 2^32 - 1 elements");
    }

    struct ggml_tensor * result = ggml_rand(ctx, key, (enum ggml_rand_dist) dist, stream, n_dims, ne);
    if (result == NULL) {
        error("Failed to create rand operation");
    }

    return R_MakeExternalPtr(result, R_NilValue, R_NilValue);
}
