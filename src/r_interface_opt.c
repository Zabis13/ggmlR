// Optimization R interface
// Training and fine-tuning support through ggml-opt

#include <R.h>
#include <Rinternals.h>
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"
#include "r_ptr_check.h"
#include "r_sched_threads.h"
#include <stdlib.h>  // malloc/free
#include <string.h>  // memcpy
#include <math.h>    // floor
#include <assert.h>

// ============================================================================
// Loss Type Constants
// ============================================================================

SEXP R_ggml_opt_loss_type_mean(void) {
    return ScalarInteger(GGML_OPT_LOSS_TYPE_MEAN);
}

SEXP R_ggml_opt_loss_type_sum(void) {
    return ScalarInteger(GGML_OPT_LOSS_TYPE_SUM);
}

SEXP R_ggml_opt_loss_type_cross_entropy(void) {
    return ScalarInteger(GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
}

SEXP R_ggml_opt_loss_type_mse(void) {
    return ScalarInteger(GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
}

SEXP R_ggml_opt_loss_type_weighted_mse(void) {
    return ScalarInteger(GGML_OPT_LOSS_TYPE_WEIGHTED_MEAN_SQUARED_ERROR);
}

SEXP R_ggml_opt_loss_type_mae(void) {
    return ScalarInteger(GGML_OPT_LOSS_TYPE_MEAN_ABSOLUTE_ERROR);
}

SEXP R_ggml_opt_loss_type_huber(void) {
    return ScalarInteger(GGML_OPT_LOSS_TYPE_HUBER);
}

SEXP R_ggml_opt_loss_type_binary_cross_entropy(void) {
    return ScalarInteger(GGML_OPT_LOSS_TYPE_BINARY_CROSS_ENTROPY);
}

SEXP R_ggml_opt_loss_type_sparse_cross_entropy(void) {
    return ScalarInteger(GGML_OPT_LOSS_TYPE_SPARSE_CROSS_ENTROPY);
}

SEXP R_ggml_opt_loss_type_custom(void) {
    return ScalarInteger(GGML_OPT_LOSS_TYPE_CUSTOM);
}

// ============================================================================
// Loss extensions (ggmlR): label smoothing, focal gamma/alpha, custom loss
// ============================================================================

#define R_OPT_EXT_MAX_HEADS 32

// Storage for the per-head arrays handed to ggml_opt_init (which copies them,
// so this only has to outlive the init call) and for the custom-loss bridge.
typedef struct {
    float         eps[R_OPT_EXT_MAX_HEADS];
    float         gamma[R_OPT_EXT_MAX_HEADS];
    const float * alpha[R_OPT_EXT_MAX_HEADS];
    int64_t       alpha_n[R_OPT_EXT_MAX_HEADS];
    float       * alpha_buf;     // R_alloc'd, freed with the .Call frame
    SEXP          custom_fns;    // list of R functions / NULL, one per head
    int           failed_head;   // -1 = none
    int64_t       max_nodes;     // custom_max_nodes in effect, for messages
    char          err[1024];     // R error message of the failing builder
} r_opt_loss_ext;

// ggml_opt_custom_loss_build_t bridge: calls the R function
//     fn(ctx, y_pred, y_true, head)
// through R_tryEvalSilent, so an R error (including ggml's own context-overflow
// check, which is an R error in this package) never longjmps through the C++
// frames of ggml_opt_init: it is recorded and NULL is returned instead. The
// pointer wrappers handed to R are cleared afterwards so that a builder which
// keeps them cannot reach the context once init is over.
static struct ggml_tensor * r_opt_custom_build(struct ggml_context * ctx,
                                               struct ggml_tensor  * outputs,
                                               struct ggml_tensor  * labels,
                                               int64_t               head,
                                               void                * userdata) {
    r_opt_loss_ext * ext = (r_opt_loss_ext *) userdata;
    SEXP fn = VECTOR_ELT(ext->custom_fns, (R_xlen_t) head);

    SEXP p_ctx = PROTECT(R_MakeExternalPtr(ctx,     R_NilValue, R_NilValue));
    SEXP p_out = PROTECT(R_MakeExternalPtr(outputs, R_NilValue, R_NilValue));
    SEXP p_lab = PROTECT(R_MakeExternalPtr(labels,  R_NilValue, R_NilValue));
    SEXP p_hd  = PROTECT(ScalarInteger((int) head));
    SEXP call  = PROTECT(lang5(fn, p_ctx, p_out, p_lab, p_hd));

    int err = 0;
    SEXP res = R_tryEvalSilent(call, R_GlobalEnv, &err);
    struct ggml_tensor * loss = NULL;
    if (err) {
        ext->failed_head = (int) head;
        // geterrmessage() via eval: R_curErrorBuf() is not part of the API.
        int  err2 = 0;
        SEXP gcall = PROTECT(lang1(install("geterrmessage")));
        SEXP msg   = PROTECT(R_tryEvalSilent(gcall, R_BaseEnv, &err2));
        const char * s = (!err2 && TYPEOF(msg) == STRSXP && XLENGTH(msg) > 0)
                         ? CHAR(STRING_ELT(msg, 0)) : "unknown error";
        snprintf(ext->err, sizeof(ext->err), "%s", s);
        UNPROTECT(2);
    } else if (TYPEOF(res) != EXTPTRSXP || R_ExternalPtrAddr(res) == NULL) {
        ext->failed_head = (int) head;
        snprintf(ext->err, sizeof(ext->err), "%s",
                 "the loss function must return a ggml tensor");
    } else {
        loss = (struct ggml_tensor *) R_ExternalPtrAddr(res);
    }

    R_ClearExternalPtr(p_ctx);
    R_ClearExternalPtr(p_out);
    R_ClearExternalPtr(p_lab);
    UNPROTECT(5);
    return loss;
}

// Fill params from an R list (or R_NilValue = all defaults):
//   list(label_smoothing = numeric[n] | NULL,
//        focal_gamma     = numeric[n] | NULL,
//        focal_alpha     = list[n] of numeric | NULL,
//        custom_fns      = list[n] of function | NULL,
//        custom_max_nodes = integer | NULL)
// Value checks are done by ggml_opt_init (one place); only lengths and R
// types are checked here.
static void r_opt_apply_loss_ext(struct ggml_opt_params * params, SEXP loss_ext,
                                 int n_head, r_opt_loss_ext * ext) {
    ext->alpha_buf   = NULL;
    ext->custom_fns  = R_NilValue;
    ext->failed_head = -1;
    ext->max_nodes   = 256;
    ext->err[0]      = '\0';
    if (loss_ext == R_NilValue) {
        return;
    }
    if (TYPEOF(loss_ext) != VECSXP) error("loss_ext must be a list");
    if (n_head > R_OPT_EXT_MAX_HEADS) error("too many output heads for loss_ext (max %d)", R_OPT_EXT_MAX_HEADS);

    SEXP nm = getAttrib(loss_ext, R_NamesSymbol);
    SEXP eps = R_NilValue, gamma = R_NilValue, alpha = R_NilValue, fns = R_NilValue, maxn = R_NilValue;
    for (int k = 0; k < LENGTH(loss_ext); ++k) {
        const char * s = CHAR(STRING_ELT(nm, k));
        SEXP v = VECTOR_ELT(loss_ext, k);
        if      (!strcmp(s, "label_smoothing"))  eps   = v;
        else if (!strcmp(s, "focal_gamma"))      gamma = v;
        else if (!strcmp(s, "focal_alpha"))      alpha = v;
        else if (!strcmp(s, "custom_fns"))       fns   = v;
        else if (!strcmp(s, "custom_max_nodes")) maxn  = v;
        else error("loss_ext: unknown field '%s'", s);
    }

    if (eps != R_NilValue) {
        if (!isReal(eps) || LENGTH(eps) != n_head) error("label_smoothing must be numeric, one value per output head");
        for (int i = 0; i < n_head; ++i) ext->eps[i] = (float) REAL(eps)[i];
        params->label_smoothing = ext->eps;
    }
    if (gamma != R_NilValue) {
        if (!isReal(gamma) || LENGTH(gamma) != n_head) error("focal_gamma must be numeric, one value per output head");
        for (int i = 0; i < n_head; ++i) ext->gamma[i] = (float) REAL(gamma)[i];
        params->focal_gamma = ext->gamma;
    }
    if (alpha != R_NilValue) {
        if (TYPEOF(alpha) != VECSXP || LENGTH(alpha) != n_head) error("focal_alpha must be a list, one entry per output head");
        R_xlen_t total = 0;
        for (int i = 0; i < n_head; ++i) {
            SEXP a = VECTOR_ELT(alpha, i);
            if (a != R_NilValue) {
                if (!isReal(a) || XLENGTH(a) < 1) error("focal_alpha[[%d]] must be a non-empty numeric vector or NULL", i + 1);
                total += XLENGTH(a);
            }
        }
        ext->alpha_buf = total > 0 ? (float *) R_alloc(total, sizeof(float)) : NULL;
        R_xlen_t off = 0;
        for (int i = 0; i < n_head; ++i) {
            SEXP a = VECTOR_ELT(alpha, i);
            if (a == R_NilValue) {
                ext->alpha[i] = NULL;
                ext->alpha_n[i] = 0;
                continue;
            }
            for (R_xlen_t c = 0; c < XLENGTH(a); ++c) ext->alpha_buf[off + c] = (float) REAL(a)[c];
            ext->alpha[i]   = ext->alpha_buf + off;
            ext->alpha_n[i] = (int64_t) XLENGTH(a);
            off += XLENGTH(a);
        }
        params->focal_alpha   = ext->alpha;
        params->focal_alpha_n = ext->alpha_n;
    }
    if (fns != R_NilValue) {
        if (TYPEOF(fns) != VECSXP || LENGTH(fns) != n_head) error("custom_fns must be a list, one entry per output head");
        for (int i = 0; i < n_head; ++i) {
            SEXP f = VECTOR_ELT(fns, i);
            if (f != R_NilValue && !isFunction(f)) error("custom_fns[[%d]] must be a function or NULL", i + 1);
        }
        ext->custom_fns         = fns;
        params->custom_build    = r_opt_custom_build;
        params->custom_build_ud = ext;
    }
    if (maxn != R_NilValue) {
        const double m = asReal(maxn);
        if (!R_FINITE(m) || m < 1) error("custom_max_nodes must be a positive number");
        params->custom_max_nodes = (int64_t) m;
        ext->max_nodes = (int64_t) m;
    }
}

// After a NULL from ggml_opt_init: report why (the custom builder's R error
// first, then ggml_opt_init's own soft-failure message), if known.
static void r_opt_loss_ext_check_failure(const r_opt_loss_ext * ext) {
    if (ext->failed_head >= 0) {
        // ggml reports a full context as a bare assert (obj_new); say what
        // the budget was so the fix is obvious.
        error("custom loss function failed for output head %d: %s\n"
              "(a custom loss may create at most custom_max_nodes = %lld tensors; "
              "if it ran out of space, raise custom_max_nodes)",
              ext->failed_head + 1, ext->err, (long long) ext->max_nodes);
    }
    // Soft failure of ggml_opt_init on the loss extensions (bad parameter,
    // misbehaving loss function): it has already freed what it created.
    const char * msg = ggml_opt_init_last_error();
    if (msg && msg[0]) {
        error("%s", msg);
    }
}

// ============================================================================
// Optimizer Type Constants
// ============================================================================

SEXP R_ggml_opt_optimizer_type_adamw(void) {
    return ScalarInteger(GGML_OPT_OPTIMIZER_TYPE_ADAMW);
}

SEXP R_ggml_opt_optimizer_type_sgd(void) {
    return ScalarInteger(GGML_OPT_OPTIMIZER_TYPE_SGD);
}

// ============================================================================
// Dataset Functions
// ============================================================================

// Create a new dataset
SEXP R_ggml_opt_dataset_init(SEXP type_data, SEXP type_label,
                              SEXP ne_datapoint, SEXP ne_label,
                              SEXP ndata, SEXP ndata_shard) {
    enum ggml_type t_data = (enum ggml_type)asInteger(type_data);
    enum ggml_type t_label = (enum ggml_type)asInteger(type_label);
    int64_t n_dp = (int64_t)asReal(ne_datapoint);
    int64_t n_lb = (int64_t)asReal(ne_label);
    int64_t n_data = (int64_t)asReal(ndata);
    int64_t n_shard = (int64_t)asReal(ndata_shard);

    ggml_opt_dataset_t dataset = ggml_opt_dataset_init(t_data, t_label, n_dp, n_lb, n_data, n_shard);

    if (dataset == NULL) {
        error("Failed to create dataset");
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(dataset, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

// Free dataset
SEXP R_ggml_opt_dataset_free(SEXP dataset_ptr) {
    ggml_opt_dataset_t dataset = (ggml_opt_dataset_t) r_ptr_freeable(dataset_ptr, "dataset");

    if (dataset != NULL) {
        ggml_opt_dataset_free(dataset);
        R_ClearExternalPtr(dataset_ptr);
    }

    return R_NilValue;
}

// ggmlR: the data points in shuffled order, 1-based (R indices), for
// ggml_fit(augment = ). Shards of one data point only (ndata_shard == 1), the
// only kind the R fit paths create.
SEXP R_ggml_opt_dataset_permutation(SEXP dataset_ptr) {
    ggml_opt_dataset_t dataset = (ggml_opt_dataset_t) r_ptr_required(dataset_ptr, "dataset");
    if (ggml_opt_dataset_ndata_shard(dataset) != 1)
        error("dataset permutation: only datasets with ndata_shard = 1 are supported");
    int64_t n = 0;
    const int64_t * perm = ggml_opt_dataset_permutation(dataset, &n);
    SEXP out = PROTECT(allocVector(REALSXP, (R_xlen_t) n));
    for (int64_t i = 0; i < n; i++) REAL(out)[i] = (double) perm[i] + 1.0;
    UNPROTECT(1);
    return out;
}

// Get number of data points
SEXP R_ggml_opt_dataset_ndata(SEXP dataset_ptr) {
    ggml_opt_dataset_t dataset = (ggml_opt_dataset_t)R_ExternalPtrAddr(dataset_ptr);

    if (dataset == NULL) {
        error("Invalid dataset pointer");
    }

    int64_t n = ggml_opt_dataset_ndata(dataset);
    return ScalarReal((double)n);
}

// Get data tensor
SEXP R_ggml_opt_dataset_data(SEXP dataset_ptr) {
    ggml_opt_dataset_t dataset = (ggml_opt_dataset_t)R_ExternalPtrAddr(dataset_ptr);

    if (dataset == NULL) {
        error("Invalid dataset pointer");
    }

    struct ggml_tensor * data = ggml_opt_dataset_data(dataset);

    SEXP ptr = PROTECT(R_MakeExternalPtr(data, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

// Get labels tensor
SEXP R_ggml_opt_dataset_labels(SEXP dataset_ptr) {
    ggml_opt_dataset_t dataset = (ggml_opt_dataset_t)R_ExternalPtrAddr(dataset_ptr);

    if (dataset == NULL) {
        error("Invalid dataset pointer");
    }

    struct ggml_tensor * labels = ggml_opt_dataset_labels(dataset);

    if (labels == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(labels, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

// Get (lazily allocating) loss weights tensor [ne0, ndata].
// ne0 == 1 is the per-datapoint case; ne0 == ne_label a per-output mask.
SEXP R_ggml_opt_dataset_weights(SEXP dataset_ptr, SEXP ne0) {
    ggml_opt_dataset_t dataset = (ggml_opt_dataset_t)R_ExternalPtrAddr(dataset_ptr);

    if (dataset == NULL) {
        error("Invalid dataset pointer");
    }

    int64_t n0 = (int64_t) asReal(ne0);
    if (n0 <= 0) {
        error("loss weight width must be a positive integer (got %g)", asReal(ne0));
    }

    struct ggml_tensor * weights = ggml_opt_dataset_weights(dataset, n0);

    SEXP ptr = PROTECT(R_MakeExternalPtr(weights, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

// ---------------------------------------------------------------------------
// Shuffle seeding (DIVERGENCE, see ggml_opt_set_rng_seed in ggml-opt.cpp).
//
// Every ggmlR shuffle of an opt dataset goes through r_opt_dataset_shuffle():
// the first one on a context seeds its mt19937 from R's RNG, later ones only
// continue that stream. One helper for the R wrapper and both C fit loops, so
// the "seed if not seeded" rule cannot drift between copies. The draw happens
// at the first shuffle, not at ggml_opt_init(): a run that never shuffles
// consumes nothing from R's RNG.
// ---------------------------------------------------------------------------

// 32 bits from a uniform in [0, 1): floor(u * 2^32), done in double so nothing
// overflows. R's unif_rand() never returns 0 or 1, but the clamp keeps the
// result in range for any input.
static uint32_t r_seed_from_unif(double u) {
    double s = floor(u * 4294967296.0);
    if (!(s >= 0.0)) s = 0.0;                     // also NaN
    if (s > 4294967295.0) s = 4294967295.0;
    return (uint32_t) s;
}

static void r_opt_seed_rng_once(ggml_opt_context_t opt_ctx) {
    if (ggml_opt_rng_seeded(opt_ctx)) return;
    GetRNGstate();
    double u = unif_rand();
    PutRNGstate();
    ggml_opt_set_rng_seed(opt_ctx, r_seed_from_unif(u));
}

static void r_opt_dataset_shuffle(ggml_opt_context_t opt_ctx,
                                  ggml_opt_dataset_t dataset, int64_t idata) {
    r_opt_seed_rng_once(opt_ctx);
    ggml_opt_dataset_shuffle(opt_ctx, dataset, idata);
}

// Internal, for tests: the seed conversion and the per-context flag.
SEXP R_ggml_opt_seed_from_unif(SEXP u) {
    return ScalarReal((double) r_seed_from_unif(asReal(u)));
}

SEXP R_ggml_opt_rng_seeded(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t)R_ExternalPtrAddr(opt_ctx_ptr);
    if (opt_ctx == NULL) {
        error("Invalid optimizer context pointer");
    }
    return ScalarLogical(ggml_opt_rng_seeded(opt_ctx));
}

// Checkpoint/resume (DIVERGENCE, see ggml_opt_rng_state_get in ggml-opt.cpp):
// list(state = <text>, seeded = <logical>), and back.
SEXP R_ggml_opt_rng_state_get(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t) r_ptr_required(opt_ctx_ptr, "optimizer context");
    const size_t n = ggml_opt_rng_state_get(opt_ctx, NULL, 0);
    char * buf = (char *) R_alloc(n + 1, 1);
    ggml_opt_rng_state_get(opt_ctx, buf, n + 1);
    SEXP out = PROTECT(allocVector(VECSXP, 2));
    SEXP nms = PROTECT(allocVector(STRSXP, 2));
    SET_VECTOR_ELT(out, 0, mkString(buf));
    SET_VECTOR_ELT(out, 1, ScalarLogical(ggml_opt_rng_seeded(opt_ctx)));
    SET_STRING_ELT(nms, 0, mkChar("state"));
    SET_STRING_ELT(nms, 1, mkChar("seeded"));
    setAttrib(out, R_NamesSymbol, nms);
    UNPROTECT(2);
    return out;
}

SEXP R_ggml_opt_rng_state_set(SEXP opt_ctx_ptr, SEXP state, SEXP seeded) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t) r_ptr_required(opt_ctx_ptr, "optimizer context");
    if (!isString(state) || XLENGTH(state) != 1 || STRING_ELT(state, 0) == NA_STRING)
        error("shuffle RNG state: 'state' must be one string");
    const int sd = asLogical(seeded);
    if (sd == NA_LOGICAL) error("shuffle RNG state: 'seeded' must be TRUE or FALSE");
    if (!ggml_opt_rng_state_set(opt_ctx, CHAR(STRING_ELT(state, 0)), sd != 0))
        error("shuffle RNG state: not a valid mt19937 state");
    return R_NilValue;
}

// 1-based (as R_ggml_opt_dataset_permutation returns it).
SEXP R_ggml_opt_dataset_set_permutation(SEXP dataset_ptr, SEXP perm) {
    ggml_opt_dataset_t dataset = (ggml_opt_dataset_t) r_ptr_required(dataset_ptr, "dataset");
    if (ggml_opt_dataset_ndata_shard(dataset) != 1)
        error("dataset permutation: only datasets with ndata_shard = 1 are supported");
    if (!isReal(perm) && !isInteger(perm))
        error("dataset permutation: 'perm' must be numeric");
    const R_xlen_t n = XLENGTH(perm);
    int64_t * p = (int64_t *) R_alloc((size_t) (n > 0 ? n : 1), sizeof(int64_t));
    for (R_xlen_t i = 0; i < n; i++) {
        const double v = isReal(perm) ? REAL(perm)[i]
                       : (INTEGER(perm)[i] == NA_INTEGER ? NAN : (double) INTEGER(perm)[i]);
        if (!(v >= 1.0) || v != floor(v) || v > (double) n)
            error("dataset permutation: element %lld is not an index in 1..%lld",
                  (long long) (i + 1), (long long) n);
        p[i] = (int64_t) v - 1;
    }
    if (!ggml_opt_dataset_set_permutation(dataset, p, (int64_t) n))
        error("dataset permutation: not a permutation of the dataset's %lld data points",
              (long long) ggml_opt_dataset_ndata(dataset));
    return R_NilValue;
}

// Shuffle dataset
SEXP R_ggml_opt_dataset_shuffle(SEXP opt_ctx_ptr, SEXP dataset_ptr, SEXP idata) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t)R_ExternalPtrAddr(opt_ctx_ptr);
    ggml_opt_dataset_t dataset = (ggml_opt_dataset_t)R_ExternalPtrAddr(dataset_ptr);

    if (opt_ctx == NULL) {
        error("Invalid optimizer context pointer");
    }
    if (dataset == NULL) {
        error("Invalid dataset pointer");
    }

    int64_t i = (int64_t)asReal(idata);
    r_opt_dataset_shuffle(opt_ctx, dataset, i);

    return R_NilValue;
}

// Get batch from dataset
SEXP R_ggml_opt_dataset_get_batch(SEXP dataset_ptr, SEXP data_batch_ptr,
                                   SEXP labels_batch_ptr, SEXP ibatch) {
    ggml_opt_dataset_t dataset = (ggml_opt_dataset_t) r_ptr_required(dataset_ptr, "dataset");
    struct ggml_tensor * data_batch = (struct ggml_tensor *) r_ptr_required(data_batch_ptr, "data_batch tensor");
    struct ggml_tensor * labels_batch =
        (struct ggml_tensor *) r_ptr_or_null(labels_batch_ptr, "labels_batch");

    if (dataset == NULL) {
        error("Invalid dataset pointer");
    }
    if (data_batch == NULL) {
        error("Invalid data_batch tensor pointer");
    }

    int64_t i = (int64_t)asReal(ibatch);
    ggml_opt_dataset_get_batch(dataset, data_batch, labels_batch, i);

    return R_NilValue;
}

// Get one output head's slice of the batch labels (multi-loss).
// data_batch may be NULL to copy only the labels: the caller copies the inputs
// once, with the first head, and the remaining heads pull just their slice.
// labels_off is 0-based, in elements, within a concatenated label row.
SEXP R_ggml_opt_dataset_get_batch_head(SEXP dataset_ptr, SEXP data_batch_ptr,
                                       SEXP labels_batch_ptr, SEXP labels_off,
                                       SEXP ibatch) {
    ggml_opt_dataset_t dataset = (ggml_opt_dataset_t) r_ptr_required(dataset_ptr, "dataset");
    struct ggml_tensor * data_batch =
        (struct ggml_tensor *) r_ptr_or_null(data_batch_ptr, "data_batch");
    struct ggml_tensor * labels_batch =
        (struct ggml_tensor *) r_ptr_required(labels_batch_ptr, "labels_batch tensor");

    const double off_d = asReal(labels_off);
    if (!R_FINITE(off_d) || off_d < 0) {
        error("labels_off must be a non-negative number");
    }

    ggml_opt_dataset_get_batch_head(dataset, data_batch, labels_batch,
                                    (int64_t) off_d, (int64_t) asReal(ibatch));
    return R_NilValue;
}

// ============================================================================
// Optimizer Context Functions
// ============================================================================

// Get default optimizer params
SEXP R_ggml_opt_default_params(SEXP sched_ptr, SEXP loss_type) {
    ggml_backend_sched_t sched = (ggml_backend_sched_t)R_ExternalPtrAddr(sched_ptr);

    if (sched == NULL) {
        error("Invalid scheduler pointer");
    }

    enum ggml_opt_loss_type lt = (enum ggml_opt_loss_type)asInteger(loss_type);
    struct ggml_opt_params params = ggml_opt_default_params(sched, lt);

    // Return as a list
    SEXP result = PROTECT(allocVector(VECSXP, 4));
    SEXP names = PROTECT(allocVector(STRSXP, 4));

    SET_STRING_ELT(names, 0, mkChar("loss_type"));
    SET_STRING_ELT(names, 1, mkChar("build_type"));
    SET_STRING_ELT(names, 2, mkChar("opt_period"));
    SET_STRING_ELT(names, 3, mkChar("optimizer"));

    SET_VECTOR_ELT(result, 0, ScalarInteger(params.loss_type));
    SET_VECTOR_ELT(result, 1, ScalarInteger(params.build_type));
    SET_VECTOR_ELT(result, 2, ScalarInteger(params.opt_period));
    SET_VECTOR_ELT(result, 3, ScalarInteger(params.optimizer));

    setAttrib(result, R_NamesSymbol, names);
    UNPROTECT(2);
    return result;
}

// Initialize optimizer context
SEXP R_ggml_opt_init(SEXP sched_ptr, SEXP loss_type, SEXP optimizer_type, SEXP opt_period,
                     SEXP ctx_compute_ptr, SEXP inputs_ptr, SEXP outputs_ptr) {
    ggml_backend_sched_t sched = (ggml_backend_sched_t)R_ExternalPtrAddr(sched_ptr);

    if (sched == NULL) {
        error("Invalid scheduler pointer");
    }

    enum ggml_opt_loss_type lt = (enum ggml_opt_loss_type)asInteger(loss_type);
    struct ggml_opt_params params = ggml_opt_default_params(sched, lt);

    params.optimizer = (enum ggml_opt_optimizer_type)asInteger(optimizer_type);
    params.opt_period = asInteger(opt_period);

    // Optional: set ctx_compute, inputs, outputs for static graph mode
    if (ctx_compute_ptr != R_NilValue) {
        params.ctx_compute = (struct ggml_context *)R_ExternalPtrAddr(ctx_compute_ptr);
    }
    if (inputs_ptr != R_NilValue) {
        params.inputs = (struct ggml_tensor *)R_ExternalPtrAddr(inputs_ptr);
    }
    if (outputs_ptr != R_NilValue) {
        params.outputs = (struct ggml_tensor *)R_ExternalPtrAddr(outputs_ptr);
    }

    r_sched_sync_cpu_threads(sched);

    ggml_opt_context_t opt_ctx = ggml_opt_init(params);

    if (opt_ctx == NULL) {
        error("Failed to initialize optimizer context");
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(opt_ctx, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

// Free optimizer context
SEXP R_ggml_opt_free(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t) r_ptr_freeable(opt_ctx_ptr, "optimizer context");

    if (opt_ctx != NULL) {
        ggml_opt_free(opt_ctx);
        R_ClearExternalPtr(opt_ctx_ptr);
    }

    return R_NilValue;
}

// Reset optimizer context
SEXP R_ggml_opt_reset(SEXP opt_ctx_ptr, SEXP optimizer) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t)R_ExternalPtrAddr(opt_ctx_ptr);

    if (opt_ctx == NULL) {
        error("Invalid optimizer context pointer");
    }

    bool reset_optimizer = asLogical(optimizer);
    ggml_opt_reset(opt_ctx, reset_optimizer);

    return R_NilValue;
}

// Check if using static graphs
SEXP R_ggml_opt_static_graphs(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t)R_ExternalPtrAddr(opt_ctx_ptr);

    if (opt_ctx == NULL) {
        error("Invalid optimizer context pointer");
    }

    bool is_static = ggml_opt_static_graphs(opt_ctx);
    return ScalarLogical(is_static);
}

// Get inputs tensor
SEXP R_ggml_opt_inputs(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t)R_ExternalPtrAddr(opt_ctx_ptr);

    if (opt_ctx == NULL) {
        error("Invalid optimizer context pointer");
    }

    struct ggml_tensor * inputs = ggml_opt_inputs(opt_ctx);

    if (inputs == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(inputs, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

// Get outputs tensor
SEXP R_ggml_opt_outputs(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t)R_ExternalPtrAddr(opt_ctx_ptr);

    if (opt_ctx == NULL) {
        error("Invalid optimizer context pointer");
    }

    struct ggml_tensor * outputs = ggml_opt_outputs(opt_ctx);

    if (outputs == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(outputs, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

// Get labels tensor
SEXP R_ggml_opt_labels(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t)R_ExternalPtrAddr(opt_ctx_ptr);

    if (opt_ctx == NULL) {
        error("Invalid optimizer context pointer");
    }

    struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);

    if (labels == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(labels, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

// Get loss tensor
SEXP R_ggml_opt_loss(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t)R_ExternalPtrAddr(opt_ctx_ptr);

    if (opt_ctx == NULL) {
        error("Invalid optimizer context pointer");
    }

    struct ggml_tensor * loss = ggml_opt_loss(opt_ctx);

    if (loss == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(loss, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

// Get predictions tensor
SEXP R_ggml_opt_pred(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t)R_ExternalPtrAddr(opt_ctx_ptr);

    if (opt_ctx == NULL) {
        error("Invalid optimizer context pointer");
    }

    struct ggml_tensor * pred = ggml_opt_pred(opt_ctx);

    if (pred == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(pred, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

// Get number of correct predictions tensor
SEXP R_ggml_opt_ncorrect(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t)R_ExternalPtrAddr(opt_ctx_ptr);

    if (opt_ctx == NULL) {
        error("Invalid optimizer context pointer");
    }

    struct ggml_tensor * ncorrect = ggml_opt_ncorrect(opt_ctx);

    if (ncorrect == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(ncorrect, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}


// ---- per-head accessors (multi-loss) ----
//
// These take a 1-based head index from R and pass a 0-based one to C. The
// arity-1 accessors above are kept as-is (head 0) so existing R callers and
// downstream packages keep working unchanged.

// Number of output heads the optimizer context was built with
SEXP R_ggml_opt_n_loss(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t) r_ptr_required(opt_ctx_ptr, "optimizer context");
    return ScalarInteger((int) ggml_opt_n_loss(opt_ctx));
}

// Shared body of the per-head accessors: validates the index against the
// context's head count and wraps the returned tensor (NULL -> R_NilValue).
static SEXP r_opt_head_tensor(SEXP opt_ctx_ptr, SEXP ihead,
                              struct ggml_tensor * (*getter)(ggml_opt_context_t, int64_t),
                              const char * what) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t) r_ptr_required(opt_ctx_ptr, "optimizer context");

    const int i = asInteger(ihead);
    const int n = (int) ggml_opt_n_loss(opt_ctx);
    // Checked here rather than in C: the C helper asserts, which would abort R.
    if (i == NA_INTEGER || i < 1 || i > n) {
        error("head index %d out of range for %s: model has %d output head%s",
              i == NA_INTEGER ? 0 : i, what, n, n == 1 ? "" : "s");
    }

    struct ggml_tensor * t = getter(opt_ctx, (int64_t) (i - 1));
    if (t == NULL) {
        return R_NilValue;
    }
    SEXP ptr = PROTECT(R_MakeExternalPtr(t, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

SEXP R_ggml_opt_outputs_i(SEXP opt_ctx_ptr, SEXP ihead) {
    return r_opt_head_tensor(opt_ctx_ptr, ihead, ggml_opt_outputs_i, "outputs");
}

// Make the next ggml_opt_alloc() allocate again; see ggml_opt_invalidate_alloc().
SEXP R_ggml_opt_invalidate_alloc(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t) r_ptr_required(opt_ctx_ptr, "optimizer context");
    ggml_opt_invalidate_alloc(opt_ctx);
    return R_NilValue;
}

// The tensor called `name` in the graph opt_ctx last computed (a copy of the
// caller's graph under static graphs; see ggml_opt_graph_tensor()). NULL when
// no such tensor -- e.g. before the first step.
SEXP R_ggml_opt_graph_tensor(SEXP opt_ctx_ptr, SEXP name) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t) r_ptr_required(opt_ctx_ptr, "optimizer context");
    if (!isString(name) || LENGTH(name) != 1) error("'name' must be a single string");
    struct ggml_tensor * t = ggml_opt_graph_tensor(opt_ctx, CHAR(STRING_ELT(name, 0)));
    if (t == NULL) return R_NilValue;
    return R_MakeExternalPtr(t, R_NilValue, R_NilValue);
}

// Node count of the graph opt_ctx last allocated (-1 before the first step).
// Internal: lets tests pin the graph structure.
SEXP R_ggml_opt_graph_n_nodes(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t) r_ptr_required(opt_ctx_ptr, "optimizer context");
    return ScalarInteger(ggml_opt_graph_n_nodes(opt_ctx));
}

SEXP R_ggml_opt_labels_i(SEXP opt_ctx_ptr, SEXP ihead) {
    return r_opt_head_tensor(opt_ctx_ptr, ihead, ggml_opt_labels_i, "labels");
}

SEXP R_ggml_opt_loss_weights_i(SEXP opt_ctx_ptr, SEXP ihead) {
    return r_opt_head_tensor(opt_ctx_ptr, ihead, ggml_opt_loss_weights_i, "loss weights");
}

SEXP R_ggml_opt_pred_i(SEXP opt_ctx_ptr, SEXP ihead) {
    return r_opt_head_tensor(opt_ctx_ptr, ihead, ggml_opt_pred_i, "predictions");
}

SEXP R_ggml_opt_ncorrect_i(SEXP opt_ctx_ptr, SEXP ihead) {
    return r_opt_head_tensor(opt_ctx_ptr, ihead, ggml_opt_ncorrect_i, "ncorrect");
}

// Per-head loss scalar BEFORE weighting/reduction (for the training history).
// R_ggml_opt_loss returns the weighted total that is actually optimized.
SEXP R_ggml_opt_loss_i(SEXP opt_ctx_ptr, SEXP ihead) {
    return r_opt_head_tensor(opt_ctx_ptr, ihead, ggml_opt_loss_i, "loss");
}

// Get optimizer type
SEXP R_ggml_opt_context_optimizer_type(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t)R_ExternalPtrAddr(opt_ctx_ptr);

    if (opt_ctx == NULL) {
        error("Invalid optimizer context pointer");
    }

    enum ggml_opt_optimizer_type opt_type = ggml_opt_context_optimizer_type(opt_ctx);
    return ScalarInteger((int)opt_type);
}

// Get optimizer name
SEXP R_ggml_opt_optimizer_name(SEXP optimizer_type) {
    enum ggml_opt_optimizer_type opt_type = (enum ggml_opt_optimizer_type)asInteger(optimizer_type);
    const char * name = ggml_opt_optimizer_name(opt_type);
    return mkString(name);
}

// ============================================================================
// Result Functions
// ============================================================================

// Initialize result
SEXP R_ggml_opt_result_init(void) {
    ggml_opt_result_t result = ggml_opt_result_init();

    if (result == NULL) {
        error("Failed to initialize result");
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(result, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

// Free result
SEXP R_ggml_opt_result_free(SEXP result_ptr) {
    ggml_opt_result_t result = (ggml_opt_result_t) r_ptr_freeable(result_ptr, "result");

    if (result != NULL) {
        ggml_opt_result_free(result);
        R_ClearExternalPtr(result_ptr);
    }

    return R_NilValue;
}

// Reset result
SEXP R_ggml_opt_result_reset(SEXP result_ptr) {
    ggml_opt_result_t result = (ggml_opt_result_t)R_ExternalPtrAddr(result_ptr);

    if (result == NULL) {
        error("Invalid result pointer");
    }

    ggml_opt_result_reset(result);
    return R_NilValue;
}

// Get number of data points from result
SEXP R_ggml_opt_result_ndata(SEXP result_ptr) {
    ggml_opt_result_t result = (ggml_opt_result_t)R_ExternalPtrAddr(result_ptr);

    if (result == NULL) {
        error("Invalid result pointer");
    }

    int64_t ndata;
    ggml_opt_result_ndata(result, &ndata);
    return ScalarReal((double)ndata);
}

// Get loss from result
SEXP R_ggml_opt_result_loss(SEXP result_ptr) {
    ggml_opt_result_t result = (ggml_opt_result_t)R_ExternalPtrAddr(result_ptr);

    if (result == NULL) {
        error("Invalid result pointer");
    }

    double loss, unc;
    ggml_opt_result_loss(result, &loss, &unc);

    SEXP r = PROTECT(allocVector(REALSXP, 2));
    REAL(r)[0] = loss;
    REAL(r)[1] = unc;

    SEXP names = PROTECT(allocVector(STRSXP, 2));
    SET_STRING_ELT(names, 0, mkChar("loss"));
    SET_STRING_ELT(names, 1, mkChar("uncertainty"));
    setAttrib(r, R_NamesSymbol, names);

    UNPROTECT(2);
    return r;
}

// Get accuracy from result
SEXP R_ggml_opt_result_accuracy(SEXP result_ptr) {
    ggml_opt_result_t result = (ggml_opt_result_t)R_ExternalPtrAddr(result_ptr);

    if (result == NULL) {
        error("Invalid result pointer");
    }

    double accuracy, unc;
    ggml_opt_result_accuracy(result, &accuracy, &unc);

    SEXP r = PROTECT(allocVector(REALSXP, 2));
    REAL(r)[0] = accuracy;
    REAL(r)[1] = unc;

    SEXP names = PROTECT(allocVector(STRSXP, 2));
    SET_STRING_ELT(names, 0, mkChar("accuracy"));
    SET_STRING_ELT(names, 1, mkChar("uncertainty"));
    setAttrib(r, R_NamesSymbol, names);

    UNPROTECT(2);
    return r;
}

// ---- per-head result accessors (multi-loss) ----
//
// ggml_opt_result_loss()/_accuracy() report the weighted total the optimizer
// actually minimizes; these report one head on its own, for the training
// history. Head indices are 1-based on the R side, 0-based in C.

// Number of heads accumulated in a result. Zero before the first epoch, so the
// caller must treat a fresh result as "no per-head data yet".
SEXP R_ggml_opt_result_n_loss(SEXP result_ptr) {
    ggml_opt_result_t result = (ggml_opt_result_t) r_ptr_required(result_ptr, "result");
    return ScalarInteger((int) ggml_opt_result_n_loss(result));
}

// Shared body: validates the 1-based head index against the result's head count
// and returns c(<value>, uncertainty). The C helpers assert on a bad index,
// which would abort R, so the range check happens here.
static SEXP r_opt_result_head_value(SEXP result_ptr, SEXP ihead,
                                    void (*getter)(ggml_opt_result_t, int64_t, double *, double *),
                                    const char * what) {
    ggml_opt_result_t result = (ggml_opt_result_t) r_ptr_required(result_ptr, "result");

    const int i = asInteger(ihead);
    const int n = (int) ggml_opt_result_n_loss(result);
    if (i == NA_INTEGER || i < 1 || i > n) {
        error("head index %d out of range for %s: result holds %d output head%s",
              i == NA_INTEGER ? 0 : i, what, n, n == 1 ? "" : "s");
    }

    double value = NA_REAL, unc = NA_REAL;
    getter(result, (int64_t) (i - 1), &value, &unc);

    SEXP r = PROTECT(allocVector(REALSXP, 2));
    // A head whose loss is not cross-entropy has no accuracy; ggml reports that
    // as NaN, which R conventions want as NA.
    REAL(r)[0] = (value != value) ? NA_REAL : value;
    REAL(r)[1] = (unc   != unc)   ? NA_REAL : unc;

    SEXP names = PROTECT(allocVector(STRSXP, 2));
    SET_STRING_ELT(names, 0, mkChar(what));
    SET_STRING_ELT(names, 1, mkChar("uncertainty"));
    setAttrib(r, R_NamesSymbol, names);

    UNPROTECT(2);
    return r;
}

SEXP R_ggml_opt_result_loss_i(SEXP result_ptr, SEXP ihead) {
    return r_opt_result_head_value(result_ptr, ihead, ggml_opt_result_loss_i, "loss");
}

SEXP R_ggml_opt_result_accuracy_i(SEXP result_ptr, SEXP ihead) {
    return r_opt_result_head_value(result_ptr, ihead, ggml_opt_result_accuracy_i, "accuracy");
}

// ============================================================================
// Computation Functions
// ============================================================================

// Allocate graph for evaluation
SEXP R_ggml_opt_alloc(SEXP opt_ctx_ptr, SEXP backward) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t)R_ExternalPtrAddr(opt_ctx_ptr);

    if (opt_ctx == NULL) {
        error("Invalid optimizer context pointer");
    }

    bool do_backward = asLogical(backward);
    ggml_opt_alloc(opt_ctx, do_backward);

    return R_NilValue;
}

// Evaluate (forward pass, optionally backward pass)
SEXP R_ggml_opt_eval(SEXP opt_ctx_ptr, SEXP result_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t)R_ExternalPtrAddr(opt_ctx_ptr);
    ggml_opt_result_t result = NULL;

    if (opt_ctx == NULL) {
        error("Invalid optimizer context pointer");
    }

    if (result_ptr != R_NilValue) {
        result = (ggml_opt_result_t)R_ExternalPtrAddr(result_ptr);
    }

    ggml_opt_eval(opt_ctx, result);

    return R_NilValue;
}

// ============================================================================
// High-Level Training Function
// ============================================================================

// Helper: get batch size from last dimension of tensor
static int64_t r_ggml_opt_batch_size(const struct ggml_tensor * t) {
    return t->ne[ggml_n_dims(t) - 1];
}

// Fit model to dataset, returning history (loss/accuracy per epoch)
SEXP R_ggml_opt_fit(SEXP sched_ptr, SEXP ctx_compute_ptr,
                    SEXP inputs_ptr, SEXP outputs_ptr,
                    SEXP dataset_ptr, SEXP loss_type, SEXP optimizer_type,
                    SEXP nepoch, SEXP nbatch_logical, SEXP val_split, SEXP silent) {

    ggml_backend_sched_t sched = (ggml_backend_sched_t) r_ptr_required(sched_ptr, "scheduler");
    struct ggml_context * ctx_compute = (struct ggml_context *) r_ptr_required(ctx_compute_ptr, "compute context");
    struct ggml_tensor * inputs = (struct ggml_tensor *) r_ptr_required(inputs_ptr, "inputs tensor");
    struct ggml_tensor * outputs = (struct ggml_tensor *) r_ptr_required(outputs_ptr, "outputs tensor");
    ggml_opt_dataset_t dataset = (ggml_opt_dataset_t) r_ptr_required(dataset_ptr, "dataset");

    if (sched == NULL) {
        error("Invalid scheduler pointer");
    }
    if (ctx_compute == NULL) {
        error("Invalid compute context pointer");
    }
    if (inputs == NULL) {
        error("Invalid inputs tensor pointer");
    }
    if (outputs == NULL) {
        error("Invalid outputs tensor pointer");
    }
    if (dataset == NULL) {
        error("Invalid dataset pointer");
    }

    enum ggml_opt_loss_type lt = (enum ggml_opt_loss_type)asInteger(loss_type);
    enum ggml_opt_optimizer_type ot = (enum ggml_opt_optimizer_type)asInteger(optimizer_type);
    int64_t n_epoch = (int64_t)asReal(nepoch);
    int64_t n_batch = (int64_t)asReal(nbatch_logical);
    float v_split = (float)asReal(val_split);
    bool is_silent = asLogical(silent);

    // Compute parameters (mirroring ggml_opt_fit logic from ggml-opt.cpp)
    const int64_t ndata = ggml_opt_dataset_data(dataset)->ne[1];
    const int64_t nbatch_physical = r_ggml_opt_batch_size(inputs);
    const int64_t opt_period = n_batch / nbatch_physical;
    const int64_t nbatches_logical = ndata / n_batch;
    const int64_t ibatch_split = (int64_t)(((1.0f - v_split) * nbatches_logical)) * opt_period;
    const int64_t idata_split = ibatch_split * nbatch_physical;

    int64_t epoch = 1;

    struct ggml_opt_params params = ggml_opt_default_params(sched, lt);
    params.ctx_compute     = ctx_compute;
    params.inputs          = inputs;
    params.outputs         = outputs;
    params.opt_period      = opt_period;
    params.get_opt_pars    = ggml_opt_get_default_optimizer_params;
    params.get_opt_pars_ud = &epoch;
    params.optimizer       = ot;
    ggml_opt_context_t opt_ctx = ggml_opt_init(params);

    if (n_batch < ndata) {
        r_opt_dataset_shuffle(opt_ctx, dataset, -1);
    }

    ggml_opt_result_t result_train = ggml_opt_result_init();
    ggml_opt_result_t result_val   = ggml_opt_result_init();

    ggml_opt_epoch_callback epoch_callback = is_silent ? NULL : ggml_opt_epoch_callback_progress_bar;

    r_sched_sync_cpu_threads(sched);

    // Allocate history arrays
    double * hist_train_loss = (double *)R_alloc(n_epoch, sizeof(double));
    double * hist_train_acc  = (double *)R_alloc(n_epoch, sizeof(double));
    double * hist_val_loss   = (double *)R_alloc(n_epoch, sizeof(double));
    double * hist_val_acc    = (double *)R_alloc(n_epoch, sizeof(double));

    for (; epoch <= n_epoch; ++epoch) {
        if (n_batch < idata_split) {
            r_opt_dataset_shuffle(opt_ctx, dataset, idata_split);
        }

        ggml_opt_result_reset(result_train);
        ggml_opt_result_reset(result_val);

        if (!is_silent) {
            Rprintf("Epoch %d/%d:\n", (int)epoch, (int)n_epoch);
        }

        ggml_opt_epoch(opt_ctx, dataset, result_train, result_val,
                       idata_split, epoch_callback, epoch_callback);

        if (!is_silent) {
            Rprintf("\n");
        }

        // Collect metrics
        int idx = (int)(epoch - 1);

        ggml_opt_result_loss(result_train, &hist_train_loss[idx], NULL);
        ggml_opt_result_accuracy(result_train, &hist_train_acc[idx], NULL);

        if (v_split > 0.0f) {
            ggml_opt_result_loss(result_val, &hist_val_loss[idx], NULL);
            ggml_opt_result_accuracy(result_val, &hist_val_acc[idx], NULL);
        } else {
            hist_val_loss[idx] = NA_REAL;
            hist_val_acc[idx]  = NA_REAL;
        }
    }

    ggml_opt_free(opt_ctx);
    ggml_opt_result_free(result_train);
    ggml_opt_result_free(result_val);

    // Build R list with history
    SEXP r_train_loss = PROTECT(allocVector(REALSXP, n_epoch));
    SEXP r_train_acc  = PROTECT(allocVector(REALSXP, n_epoch));
    SEXP r_val_loss   = PROTECT(allocVector(REALSXP, n_epoch));
    SEXP r_val_acc    = PROTECT(allocVector(REALSXP, n_epoch));

    memcpy(REAL(r_train_loss), hist_train_loss, n_epoch * sizeof(double));
    memcpy(REAL(r_train_acc),  hist_train_acc,  n_epoch * sizeof(double));
    memcpy(REAL(r_val_loss),   hist_val_loss,   n_epoch * sizeof(double));
    memcpy(REAL(r_val_acc),    hist_val_acc,    n_epoch * sizeof(double));

    SEXP result = PROTECT(allocVector(VECSXP, 4));
    SEXP names = PROTECT(allocVector(STRSXP, 4));

    SET_VECTOR_ELT(result, 0, r_train_loss);
    SET_VECTOR_ELT(result, 1, r_train_acc);
    SET_VECTOR_ELT(result, 2, r_val_loss);
    SET_VECTOR_ELT(result, 3, r_val_acc);

    SET_STRING_ELT(names, 0, mkChar("train_loss"));
    SET_STRING_ELT(names, 1, mkChar("train_accuracy"));
    SET_STRING_ELT(names, 2, mkChar("val_loss"));
    SET_STRING_ELT(names, 3, mkChar("val_accuracy"));

    setAttrib(result, R_NamesSymbol, names);
    UNPROTECT(6);
    return result;
}

// ---- multi-head fit ----

// Per-head losses and accuracies now come from ggml_opt_result itself
// (ggml_opt_result_loss_i / _accuracy_i), so no epoch-callback accumulator and
// no file-static state are needed here.
#define R_OPT_MAX_HEADS 32

// Fit a multi-output model. outputs_list/loss_types/loss_weights/labels_offs
// are parallel, one entry per output head. Returns the usual history plus a
// "head_loss" matrix [n_epoch x n_head] of the unweighted per-head losses, so
// the caller can see which head is not learning.
SEXP R_ggml_opt_fit_multi(SEXP sched_ptr, SEXP ctx_compute_ptr,
                          SEXP inputs_ptr, SEXP outputs_list,
                          SEXP dataset_ptr, SEXP loss_types, SEXP loss_weights,
                          SEXP labels_offs, SEXP optimizer_type,
                          SEXP nepoch, SEXP nbatch_logical, SEXP val_split, SEXP silent) {

    ggml_backend_sched_t sched = (ggml_backend_sched_t) r_ptr_required(sched_ptr, "scheduler");
    struct ggml_context * ctx_compute = (struct ggml_context *) r_ptr_required(ctx_compute_ptr, "compute context");
    struct ggml_tensor * inputs = (struct ggml_tensor *) r_ptr_required(inputs_ptr, "inputs tensor");
    ggml_opt_dataset_t dataset = (ggml_opt_dataset_t) r_ptr_required(dataset_ptr, "dataset");

    if (TYPEOF(outputs_list) != VECSXP) {
        error("outputs must be a list of tensor pointers");
    }
    const int n_head = LENGTH(outputs_list);
    if (n_head < 1) {
        error("outputs must contain at least one output head");
    }
    if (n_head > R_OPT_MAX_HEADS) {
        error("too many output heads: %d (max %d)", n_head, R_OPT_MAX_HEADS);
    }
    if (LENGTH(loss_types) != n_head) {
        error("loss must have one entry per output head (%d given, %d expected)",
              LENGTH(loss_types), n_head);
    }
    if (LENGTH(loss_weights) != n_head) {
        error("loss_weights must have one entry per output head (%d given, %d expected)",
              LENGTH(loss_weights), n_head);
    }
    if (LENGTH(labels_offs) != n_head) {
        error("labels_offs must have one entry per output head (%d given, %d expected)",
              LENGTH(labels_offs), n_head);
    }

    struct ggml_tensor * outs[R_OPT_MAX_HEADS];
    enum ggml_opt_loss_type lts[R_OPT_MAX_HEADS];
    float                   lws[R_OPT_MAX_HEADS];
    int64_t                 offs[R_OPT_MAX_HEADS];

    for (int i = 0; i < n_head; ++i) {
        outs[i] = (struct ggml_tensor *) r_ptr_required(VECTOR_ELT(outputs_list, i), "output tensor");
        lts[i]  = (enum ggml_opt_loss_type) INTEGER(loss_types)[i];
        lws[i]  = (float) REAL(loss_weights)[i];
        offs[i] = (int64_t) REAL(labels_offs)[i];
    }

    enum ggml_opt_optimizer_type ot = (enum ggml_opt_optimizer_type) asInteger(optimizer_type);
    int64_t n_epoch = (int64_t) asReal(nepoch);
    int64_t n_batch = (int64_t) asReal(nbatch_logical);
    float   v_split = (float)   asReal(val_split);
    bool    is_silent = asLogical(silent);

    const int64_t ndata           = ggml_opt_dataset_data(dataset)->ne[1];
    const int64_t nbatch_physical = r_ggml_opt_batch_size(inputs);
    if (nbatch_physical <= 0 || n_batch % nbatch_physical != 0) {
        error("nbatch_logical (%g) must be a multiple of the physical batch size (%g)",
              (double) n_batch, (double) nbatch_physical);
    }
    const int64_t opt_period       = n_batch / nbatch_physical;
    const int64_t nbatches_logical = ndata / n_batch;
    const int64_t ibatch_split     = (int64_t)(((1.0f - v_split) * nbatches_logical)) * opt_period;
    const int64_t idata_split      = ibatch_split * nbatch_physical;

    int64_t epoch = 1;

    struct ggml_opt_params params = ggml_opt_default_params_multi(sched, n_head, lts, lws);
    params.ctx_compute     = ctx_compute;
    params.inputs          = inputs;
    params.outputs_multi   = outs;
    params.opt_period      = opt_period;
    params.get_opt_pars    = ggml_opt_get_default_optimizer_params;
    params.get_opt_pars_ud = &epoch;
    params.optimizer       = ot;
    ggml_opt_context_t opt_ctx = ggml_opt_init(params);

    ggml_opt_set_labels_offs(opt_ctx, n_head, offs);

    if (n_batch < ndata) {
        r_opt_dataset_shuffle(opt_ctx, dataset, -1);
    }

    ggml_opt_result_t result_train = ggml_opt_result_init();
    ggml_opt_result_t result_val   = ggml_opt_result_init();

    r_sched_sync_cpu_threads(sched);

    double * hist_train_loss = (double *) R_alloc(n_epoch, sizeof(double));
    double * hist_train_acc  = (double *) R_alloc(n_epoch, sizeof(double));
    double * hist_val_loss   = (double *) R_alloc(n_epoch, sizeof(double));
    double * hist_val_acc    = (double *) R_alloc(n_epoch, sizeof(double));
    // column-major [n_epoch x n_head], matching R's matrix layout
    double * hist_head_loss  = (double *) R_alloc(n_epoch * n_head, sizeof(double));
    double * hist_head_acc   = (double *) R_alloc(n_epoch * n_head, sizeof(double));

    for (; epoch <= n_epoch; ++epoch) {
        if (n_batch < idata_split) {
            r_opt_dataset_shuffle(opt_ctx, dataset, idata_split);
        }

        ggml_opt_result_reset(result_train);
        ggml_opt_result_reset(result_val);

        if (!is_silent) {
            Rprintf("Epoch %d/%d:\n", (int) epoch, (int) n_epoch);
        }

        ggml_opt_epoch(opt_ctx, dataset, result_train, result_val,
                       idata_split, NULL, NULL);

        if (!is_silent) {
            Rprintf("\n");
        }

        const int idx = (int) (epoch - 1);

        ggml_opt_result_loss(result_train, &hist_train_loss[idx], NULL);
        ggml_opt_result_accuracy(result_train, &hist_train_acc[idx], NULL);

        // Per-head training loss and accuracy, straight from the result.
        for (int i = 0; i < n_head; ++i) {
            double lv = NA_REAL, av = NA_REAL;
            if (i < (int) ggml_opt_result_n_loss(result_train)) {
                ggml_opt_result_loss_i(result_train, (int64_t) i, &lv, NULL);
                ggml_opt_result_accuracy_i(result_train, (int64_t) i, &av, NULL);
            }
            hist_head_loss[idx + (size_t) i * n_epoch] = lv;
            // NaN (non-CE head) becomes NA on the R side.
            hist_head_acc[idx + (size_t) i * n_epoch] = (av != av) ? NA_REAL : av;
        }

        if (v_split > 0.0f) {
            ggml_opt_result_loss(result_val, &hist_val_loss[idx], NULL);
            ggml_opt_result_accuracy(result_val, &hist_val_acc[idx], NULL);
        } else {
            hist_val_loss[idx] = NA_REAL;
            hist_val_acc[idx]  = NA_REAL;
        }
    }

    ggml_opt_free(opt_ctx);
    ggml_opt_result_free(result_train);
    ggml_opt_result_free(result_val);

    SEXP r_train_loss = PROTECT(allocVector(REALSXP, n_epoch));
    SEXP r_train_acc  = PROTECT(allocVector(REALSXP, n_epoch));
    SEXP r_val_loss   = PROTECT(allocVector(REALSXP, n_epoch));
    SEXP r_val_acc    = PROTECT(allocVector(REALSXP, n_epoch));
    SEXP r_head_loss  = PROTECT(allocMatrix(REALSXP, n_epoch, n_head));
    SEXP r_head_acc   = PROTECT(allocMatrix(REALSXP, n_epoch, n_head));

    memcpy(REAL(r_train_loss), hist_train_loss, n_epoch * sizeof(double));
    memcpy(REAL(r_train_acc),  hist_train_acc,  n_epoch * sizeof(double));
    memcpy(REAL(r_val_loss),   hist_val_loss,   n_epoch * sizeof(double));
    memcpy(REAL(r_val_acc),    hist_val_acc,    n_epoch * sizeof(double));
    memcpy(REAL(r_head_loss),  hist_head_loss,  (size_t) n_epoch * n_head * sizeof(double));
    memcpy(REAL(r_head_acc),   hist_head_acc,   (size_t) n_epoch * n_head * sizeof(double));

    SEXP result = PROTECT(allocVector(VECSXP, 6));
    SEXP names  = PROTECT(allocVector(STRSXP, 6));

    SET_VECTOR_ELT(result, 0, r_train_loss);
    SET_VECTOR_ELT(result, 1, r_train_acc);
    SET_VECTOR_ELT(result, 2, r_val_loss);
    SET_VECTOR_ELT(result, 3, r_val_acc);
    SET_VECTOR_ELT(result, 4, r_head_loss);
    SET_VECTOR_ELT(result, 5, r_head_acc);

    SET_STRING_ELT(names, 0, mkChar("train_loss"));
    SET_STRING_ELT(names, 1, mkChar("train_accuracy"));
    SET_STRING_ELT(names, 2, mkChar("val_loss"));
    SET_STRING_ELT(names, 3, mkChar("val_accuracy"));
    SET_STRING_ELT(names, 4, mkChar("head_loss"));
    SET_STRING_ELT(names, 5, mkChar("head_accuracy"));

    setAttrib(result, R_NamesSymbol, names);
    UNPROTECT(8);
    return result;
}

// ============================================================================
// Additional Functions
// ============================================================================

// Get gradient accumulator for a node
SEXP R_ggml_opt_grad_acc(SEXP opt_ctx_ptr, SEXP node_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t)R_ExternalPtrAddr(opt_ctx_ptr);
    struct ggml_tensor * node = (struct ggml_tensor *)R_ExternalPtrAddr(node_ptr);

    if (opt_ctx == NULL) {
        error("Invalid optimizer context pointer");
    }
    if (node == NULL) {
        error("Invalid node tensor pointer");
    }

    struct ggml_tensor * grad_acc = ggml_opt_grad_acc(opt_ctx, node);

    if (grad_acc == NULL) {
        return R_NilValue;
    }

    SEXP ptr = PROTECT(R_MakeExternalPtr(grad_acc, R_NilValue, R_NilValue));
    UNPROTECT(1);
    return ptr;
}

// Get predictions from result (returns integer vector of length ndata)
SEXP R_ggml_opt_result_pred(SEXP result_ptr) {
    ggml_opt_result_t result = (ggml_opt_result_t)R_ExternalPtrAddr(result_ptr);

    if (result == NULL) {
        error("Invalid result pointer");
    }

    // First get ndata
    int64_t ndata;
    ggml_opt_result_ndata(result, &ndata);

    if (ndata <= 0) {
        return allocVector(INTSXP, 0);
    }

    // Allocate R integer vector
    SEXP r_pred = PROTECT(allocVector(INTSXP, (R_xlen_t)ndata));

    // Get predictions
    ggml_opt_result_pred(result, INTEGER(r_pred));

    UNPROTECT(1);
    return r_pred;
}

// Prepare allocation for non-static graphs
SEXP R_ggml_opt_prepare_alloc(SEXP opt_ctx_ptr, SEXP ctx_compute_ptr,
                               SEXP graph_ptr, SEXP inputs_ptr, SEXP outputs_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t) r_ptr_required(opt_ctx_ptr, "optimizer context");
    struct ggml_context * ctx_compute = (struct ggml_context *) r_ptr_required(ctx_compute_ptr, "compute context");
    struct ggml_cgraph * gf = (struct ggml_cgraph *) r_ptr_required(graph_ptr, "graph");
    struct ggml_tensor * inputs = (struct ggml_tensor *) r_ptr_required(inputs_ptr, "inputs tensor");
    struct ggml_tensor * outputs = (struct ggml_tensor *) r_ptr_required(outputs_ptr, "outputs tensor");

    if (opt_ctx == NULL) {
        error("Invalid optimizer context pointer");
    }
    if (ctx_compute == NULL) {
        error("Invalid compute context pointer");
    }
    if (gf == NULL) {
        error("Invalid graph pointer");
    }
    if (inputs == NULL) {
        error("Invalid inputs tensor pointer");
    }
    if (outputs == NULL) {
        error("Invalid outputs tensor pointer");
    }

    ggml_opt_prepare_alloc(opt_ctx, ctx_compute, gf, inputs, outputs);

    return R_NilValue;
}

// ============================================================================
// R Callback Support for ggml_opt_epoch
// ============================================================================

// Global storage for R callback functions (protected from GC)
// Initialized to NULL, will be set to R_NilValue when needed
static SEXP g_callback_train = NULL;
static SEXP g_callback_eval = NULL;

// C wrapper that calls R callback function
static void r_callback_wrapper(
        bool               train,
        ggml_opt_context_t opt_ctx,
        ggml_opt_dataset_t dataset,
        ggml_opt_result_t  result,
        int64_t            ibatch,
        int64_t            ibatch_max,
        int64_t            t_start_us) {

    // Select the appropriate R callback
    SEXP callback = train ? g_callback_train : g_callback_eval;

    if (callback == NULL || callback == R_NilValue || !Rf_isFunction(callback)) {
        return;
    }

    // Build the call: callback(train, ibatch, ibatch_max, t_start_us, result)
    // We pass simplified arguments that are easy to use in R
    SEXP call = PROTECT(Rf_allocVector(LANGSXP, 6));
    SETCAR(call, callback);

    SEXP args = CDR(call);
    SETCAR(args, Rf_ScalarLogical(train));

    args = CDR(args);
    SETCAR(args, Rf_ScalarReal((double)ibatch));

    args = CDR(args);
    SETCAR(args, Rf_ScalarReal((double)ibatch_max));

    args = CDR(args);
    SETCAR(args, Rf_ScalarReal((double)t_start_us));

    args = CDR(args);
    // Pass result as external pointer so user can query loss/accuracy
    SEXP result_ptr = PROTECT(R_MakeExternalPtr(result, R_NilValue, R_NilValue));
    SETCAR(args, result_ptr);

    // Evaluate the call in the global environment
    // Use R_tryEval to catch R errors without crashing
    int error_occurred = 0;
    R_tryEval(call, R_GlobalEnv, &error_occurred);

    if (error_occurred) {
        Rf_warning("Error in R callback function");
    }

    UNPROTECT(2);
}

// ============================================================================
// Dropout masks (ggmlR): resampled per training batch inside ggml_opt_epoch.
//
// A dropout layer computes x * m * 1/(1 - rate) (inverted dropout), m a 0/1
// mask tensor held outside the compute graph.
//   train: m ~ Bernoulli(1 - rate), fresh for every training batch;
//   eval:  m = 1 - rate, so m * 1/(1 - rate) = 1 (to float rounding) and the
//          layer is the identity -- validation batches run on the same
//          training graph, and must not be dropped out.
// ggml_opt_epoch calls callback_train after every training batch, so the masks
// for batch k + 1 are drawn there, and after the last one the eval masks are
// set for the validation part. The RNG (xoshiro256**) is seeded by the caller
// from R's RNG, so set.seed() reproduces a run.
// ============================================================================
typedef struct {
    int                     n;
    struct ggml_tensor   ** masks;
    double                * rates;
    uint64_t                s[4];
    ggml_opt_epoch_callback inner;   // the callback the dropout one wraps
} r_dropout_state;

static r_dropout_state g_dropout;
static bool            g_dropout_active = false;

static uint64_t r_rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static uint64_t r_xoshiro_next(uint64_t * s) {
    const uint64_t result = r_rotl64(s[1] * 5, 7) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t;
    s[3] = r_rotl64(s[3], 45);
    return result;
}

static void r_xoshiro_seed(uint64_t * s, uint64_t seed) {
    for (int i = 0; i < 4; i++) {       // splitmix64
        uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        s[i] = z ^ (z >> 31);
    }
}

// Parses list(masks = <list of tensors>, rates = <double>, seed = <2 doubles>)
// into d. All checks happen here, before anything is written; arrays come from
// R_alloc and live until the .Call returns.
static void r_dropout_setup(SEXP spec, r_dropout_state * d) {
    if (TYPEOF(spec) != VECSXP || Rf_length(spec) != 3) error("invalid dropout spec");
    SEXP masks = VECTOR_ELT(spec, 0);
    SEXP rates = VECTOR_ELT(spec, 1);
    SEXP seed  = VECTOR_ELT(spec, 2);
    if (TYPEOF(masks) != VECSXP || TYPEOF(rates) != REALSXP ||
        Rf_length(masks) != Rf_length(rates) || TYPEOF(seed) != REALSXP || Rf_length(seed) != 2)
        error("invalid dropout spec");

    d->n     = Rf_length(masks);
    d->masks = (struct ggml_tensor **) R_alloc(d->n > 0 ? d->n : 1, sizeof(*d->masks));
    d->rates = (double *) R_alloc(d->n > 0 ? d->n : 1, sizeof(double));
    for (int i = 0; i < d->n; i++) {
        struct ggml_tensor * t = (struct ggml_tensor *) r_ptr_required(VECTOR_ELT(masks, i), "dropout mask");
        if (t->type != GGML_TYPE_F32 || t->buffer == NULL)
            error("dropout mask %d must be an allocated F32 tensor", i + 1);
        const double r = REAL(rates)[i];
        if (!R_FINITE(r) || r < 0.0 || r >= 1.0)
            error("dropout rate %d must be in [0, 1)", i + 1);
        d->masks[i] = t;
        d->rates[i] = r;
    }
    const uint64_t hi = (uint64_t) REAL(seed)[0], lo = (uint64_t) REAL(seed)[1];
    r_xoshiro_seed(d->s, (hi << 31) ^ lo);
    d->inner = NULL;
}

static void r_dropout_fill(r_dropout_state * d, bool train) {
    for (int i = 0; i < d->n; i++) {
        struct ggml_tensor * t = d->masks[i];
        const int64_t n = ggml_nelements(t);
        const float keep = (float) (1.0 - d->rates[i]);
        float * buf = (float *) malloc((size_t) n * sizeof(float));
        if (buf == NULL) Rf_error("dropout: out of memory for a mask of %.0f values", (double) n);
        if (train) {
            for (int64_t j = 0; j < n; j++) {
                // 24 random bits: exact in a float, uniform on [0, 1).
                const float u = (float) (r_xoshiro_next(d->s) >> 40) * (1.0f / 16777216.0f);
                buf[j] = u < keep ? 1.0f : 0.0f;
            }
        } else {
            for (int64_t j = 0; j < n; j++) buf[j] = keep;
        }
        ggml_backend_tensor_set(t, buf, 0, ggml_nbytes(t));
        free(buf);
    }
}

// Wraps the train callback: resample after each training batch, set the eval
// masks after the last one, then hand over to the wrapped callback.
static void r_dropout_callback(
        bool               train,
        ggml_opt_context_t opt_ctx,
        ggml_opt_dataset_t dataset,
        ggml_opt_result_t  result,
        int64_t            ibatch,
        int64_t            ibatch_max,
        int64_t            t_start_us) {
    if (train && g_dropout_active) {
        r_dropout_fill(&g_dropout, /*train =*/ ibatch < ibatch_max);
    }
    if (g_dropout.inner) {
        g_dropout.inner(train, opt_ctx, dataset, result, ibatch, ibatch_max, t_start_us);
    }
}

// Fill the masks once from R: train = TRUE draws a fresh Bernoulli mask, FALSE
// sets the eval value (identity). For R-side loops (trainer, generator).
SEXP R_ggml_dropout_fill(SEXP spec, SEXP train) {
    r_dropout_state d;
    r_dropout_setup(spec, &d);
    r_dropout_fill(&d, asLogical(train) == TRUE);
    return R_NilValue;
}

// ============================================================================
// Per-batch statistics (ggmlR): ggml_callback_cost_tracker().
//
// A recorder holds, per phase (0 = train, 1 = validation), the wall time of
// every batch and the peak of the sampled device memory. A "tick" closes a
// batch: time since the previous tick, then (maybe) one memory query. The C
// epoch (ggml_opt_epoch) ticks from its per-batch callback; the R-side loops
// tick after ggml_opt_eval(). Both run after ggml_backend_sched_graph_compute(),
// which waits for the device, so the times cover the whole synchronized step
// (data upload included), not just the submission of asynchronous work. The
// recorder's own work (the memory query) is excluded: the clock restarts after
// it.
//
// Device memory is device-wide usage (total - free, VK_EXT_memory_budget on
// Vulkan), other processes included -- not the memory of this process. The
// query is expensive (~100 us on RADV), so it is time-sampled, as NVML-style
// monitors do: at most once per `mem_interval_us` on ticks, and always at the
// start of an epoch (reset) and at its end (get). The peak is the maximum over
// those samples, a lower bound on the true peak. A device that reports
// free == total (no budget support) gives NA. Interval 0 queries on every tick.
// ============================================================================
typedef struct {
    ggml_backend_dev_t dev;              // NULL: no device memory sampling
    int64_t            t_prev_us;
    double           * ms[2];
    R_xlen_t           n[2], cap[2];
    double             mem_peak;         // bytes; NA_REAL until a valid sample
    int64_t            mem_interval_us;  // min time between tick queries
    int64_t            t_mem_us;         // last query; -1 = none yet
    double             n_mem_queries;    // queries since the last reset
} r_batch_rec;

static void r_batch_rec_finalize(SEXP ptr) {
    r_batch_rec * r = (r_batch_rec *) R_ExternalPtrAddr(ptr);
    if (r == NULL) return;
    free(r->ms[0]);
    free(r->ms[1]);
    free(r);
    R_ClearExternalPtr(ptr);
}

static r_batch_rec * r_batch_rec_get(SEXP ptr) {
    if (TYPEOF(ptr) != EXTPTRSXP) error("invalid batch recorder");
    r_batch_rec * r = (r_batch_rec *) R_ExternalPtrAddr(ptr);
    if (r == NULL) error("batch recorder has been freed");
    return r;
}

// force: query regardless of the interval (epoch boundaries).
static void r_batch_rec_sample_mem(r_batch_rec * r, bool force) {
    if (r->dev == NULL) return;
    const int64_t now = ggml_time_us();
    if (!force && r->t_mem_us >= 0 && now - r->t_mem_us < r->mem_interval_us) return;
    r->t_mem_us = now;
    r->n_mem_queries += 1.0;
    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(r->dev, &free_b, &total_b);
    if (total_b == 0 || free_b >= total_b) return;   // no usage information
    const double used = (double) (total_b - free_b);
    if (ISNA(r->mem_peak) || used > r->mem_peak) r->mem_peak = used;
}

// No R allocation and no R error: also called from inside ggml_opt_epoch.
static void r_batch_rec_tick(r_batch_rec * r, int phase) {
    const int64_t now = ggml_time_us();
    if (r->n[phase] == r->cap[phase]) {
        const R_xlen_t cap = r->cap[phase] ? 2 * r->cap[phase] : 256;
        double * p = (double *) realloc(r->ms[phase], (size_t) cap * sizeof(double));
        if (p == NULL) return;   // drop the sample rather than fail training
        r->ms[phase]  = p;
        r->cap[phase] = cap;
    }
    r->ms[phase][r->n[phase]++] = (double) (now - r->t_prev_us) / 1000.0;
    r_batch_rec_sample_mem(r, false);
    r->t_prev_us = ggml_time_us();   // the next batch starts after our own work
}

// device: a ggml_backend_dev_t external pointer, or NULL for none.
// mem_interval_ms: minimum time between device memory queries on ticks.
SEXP R_ggml_batch_rec_new(SEXP device, SEXP mem_interval_ms) {
    const double iv = asReal(mem_interval_ms);
    if (!R_FINITE(iv) || iv < 0) error("batch recorder: mem_interval_ms must be >= 0");
    ggml_time_init();
    r_batch_rec * r = (r_batch_rec *) calloc(1, sizeof(r_batch_rec));
    if (r == NULL) error("batch recorder: out of memory");
    r->dev             = device == R_NilValue ? NULL : (ggml_backend_dev_t) R_ExternalPtrAddr(device);
    r->mem_peak        = NA_REAL;
    r->mem_interval_us = (int64_t) (iv * 1000.0);
    r->t_mem_us        = -1;
    SEXP ptr = PROTECT(R_MakeExternalPtr(r, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ptr, r_batch_rec_finalize, TRUE);
    UNPROTECT(1);
    return ptr;
}

// Start of an epoch's batches: clear, take a first (forced) sample, then start
// the clock.
SEXP R_ggml_batch_rec_reset(SEXP ptr) {
    r_batch_rec * r = r_batch_rec_get(ptr);
    r->n[0] = r->n[1] = 0;
    r->mem_peak      = NA_REAL;
    r->n_mem_queries = 0.0;
    r_batch_rec_sample_mem(r, true);
    r->t_prev_us = ggml_time_us();
    return R_NilValue;
}

// phase: 0 = train, 1 = validation.
SEXP R_ggml_batch_rec_tick(SEXP ptr, SEXP phase) {
    r_batch_rec * r = r_batch_rec_get(ptr);
    const int ph = asInteger(phase);
    if (ph != 0 && ph != 1) error("batch recorder: phase must be 0 or 1");
    r_batch_rec_tick(r, ph);
    return R_NilValue;
}

// End of an epoch: one forced sample, then
// list(train_ms, val_ms, device_mem_peak, n_mem_queries).
SEXP R_ggml_batch_rec_get(SEXP ptr) {
    r_batch_rec * r = r_batch_rec_get(ptr);
    r_batch_rec_sample_mem(r, true);
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 4));
    SEXP nms = PROTECT(Rf_allocVector(STRSXP, 4));
    for (int ph = 0; ph < 2; ph++) {
        SEXP v = Rf_allocVector(REALSXP, r->n[ph]);
        SET_VECTOR_ELT(out, ph, v);
        if (r->n[ph] > 0) memcpy(REAL(v), r->ms[ph], (size_t) r->n[ph] * sizeof(double));
    }
    SET_VECTOR_ELT(out, 2, Rf_ScalarReal(r->mem_peak));
    SET_VECTOR_ELT(out, 3, Rf_ScalarReal(r->n_mem_queries));
    SET_STRING_ELT(nms, 0, Rf_mkChar("train_ms"));
    SET_STRING_ELT(nms, 1, Rf_mkChar("val_ms"));
    SET_STRING_ELT(nms, 2, Rf_mkChar("device_mem_peak"));
    SET_STRING_ELT(nms, 3, Rf_mkChar("n_mem_queries"));
    Rf_setAttrib(out, R_NamesSymbol, nms);
    UNPROTECT(2);
    return out;
}

// ggml_opt_epoch hook: tick, then hand over to the callback it wraps (the
// progress bar, the dropout resampler, an R function -- or none).
static r_batch_rec           * g_batch_rec        = NULL;
static ggml_opt_epoch_callback g_batch_inner_train = NULL;
static ggml_opt_epoch_callback g_batch_inner_eval  = NULL;

static void r_batch_rec_callback(
        bool               train,
        ggml_opt_context_t opt_ctx,
        ggml_opt_dataset_t dataset,
        ggml_opt_result_t  result,
        int64_t            ibatch,
        int64_t            ibatch_max,
        int64_t            t_start_us) {
    if (g_batch_rec) r_batch_rec_tick(g_batch_rec, train ? 0 : 1);
    ggml_opt_epoch_callback inner = train ? g_batch_inner_train : g_batch_inner_eval;
    if (inner) inner(train, opt_ctx, dataset, result, ibatch, ibatch_max, t_start_us);
}

// Trainable parameters reachable from `tensor` (e.g. the optimizer's loss):
// the elements of every distinct tensor flagged GGML_TENSOR_FLAG_PARAM. An
// iterative walk over src[] with an open-addressing set of visited pointers.
// 1 = inserted, 0 = already present, -1 = out of memory.
static int r_ptrset_insert(const void *** set, size_t * cap, size_t * n, const void * p) {
    if (2 * (*n + 1) > *cap) {
        const size_t ncap = *cap ? 2 * *cap : 1024;
        const void ** ns = (const void **) calloc(ncap, sizeof(void *));
        if (ns == NULL) return -1;
        for (size_t i = 0; i < *cap; i++) {
            const void * q = (*set)[i];
            if (q == NULL) continue;
            size_t h = ((uintptr_t) q >> 4) & (ncap - 1);
            while (ns[h]) h = (h + 1) & (ncap - 1);
            ns[h] = q;
        }
        free((void *) *set);
        *set = ns;
        *cap = ncap;
    }
    size_t h = ((uintptr_t) p >> 4) & (*cap - 1);
    while ((*set)[h]) {
        if ((*set)[h] == p) return 0;   // already visited
        h = (h + 1) & (*cap - 1);
    }
    (*set)[h] = p;
    (*n)++;
    return 1;
}

SEXP R_ggml_count_params(SEXP tensor_ptr) {
    struct ggml_tensor * root = (struct ggml_tensor *) r_ptr_required(tensor_ptr, "tensor");
    const void ** set = NULL;
    size_t cap = 0, n = 0;
    size_t stack_cap = 1024, sp = 0;
    struct ggml_tensor ** stack = (struct ggml_tensor **) malloc(stack_cap * sizeof(*stack));
    if (stack == NULL) error("count_params: out of memory");
    double total = 0.0;
    bool oom = r_ptrset_insert(&set, &cap, &n, root) < 0;
    if (!oom) stack[sp++] = root;
    while (sp > 0 && !oom) {
        struct ggml_tensor * t = stack[--sp];
        if (t->flags & GGML_TENSOR_FLAG_PARAM) total += (double) ggml_nelements(t);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * s = t->src[j];
            if (s == NULL) continue;
            const int ins = r_ptrset_insert(&set, &cap, &n, s);
            if (ins < 0) { oom = true; break; }
            if (ins == 0) continue;
            if (sp == stack_cap) {
                stack_cap *= 2;
                struct ggml_tensor ** ns = (struct ggml_tensor **) realloc(stack, stack_cap * sizeof(*stack));
                if (ns == NULL) { oom = true; break; }
                stack = ns;
            }
            stack[sp++] = s;
        }
    }
    free((void *) set);
    free(stack);
    if (oom) error("count_params: out of memory");
    return Rf_ScalarReal(total);
}

// Run one epoch with R callback support
SEXP R_ggml_opt_epoch(SEXP opt_ctx_ptr, SEXP dataset_ptr,
                       SEXP result_train_ptr, SEXP result_eval_ptr,
                       SEXP idata_split, SEXP callback_train, SEXP callback_eval,
                       SEXP dropout, SEXP batch_rec) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t) r_ptr_required(opt_ctx_ptr, "optimizer context");
    ggml_opt_dataset_t dataset = (ggml_opt_dataset_t) r_ptr_required(dataset_ptr, "dataset");

    ggml_opt_result_t result_train = NULL;
    ggml_opt_result_t result_eval = NULL;

    if (opt_ctx == NULL) {
        error("Invalid optimizer context pointer");
    }
    if (dataset == NULL) {
        error("Invalid dataset pointer");
    }

    if (result_train_ptr != R_NilValue) {
        result_train = (ggml_opt_result_t)R_ExternalPtrAddr(result_train_ptr);
    }
    if (result_eval_ptr != R_NilValue) {
        result_eval = (ggml_opt_result_t)R_ExternalPtrAddr(result_eval_ptr);
    }

    int64_t split = (int64_t)asReal(idata_split);

    // Determine callbacks
    ggml_opt_epoch_callback cb_train_func = NULL;
    ggml_opt_epoch_callback cb_eval_func = NULL;

    // Store R callbacks in global variables (protected)
    // Check if callback_train is a function or special value
    if (Rf_isFunction(callback_train)) {
        R_PreserveObject(callback_train);
        g_callback_train = callback_train;
        cb_train_func = r_callback_wrapper;
    } else if (Rf_isLogical(callback_train) && asLogical(callback_train)) {
        // TRUE means use built-in progress bar
        cb_train_func = ggml_opt_epoch_callback_progress_bar;
    } else {
        g_callback_train = NULL;
    }

    if (Rf_isFunction(callback_eval)) {
        R_PreserveObject(callback_eval);
        g_callback_eval = callback_eval;
        cb_eval_func = r_callback_wrapper;
    } else if (Rf_isLogical(callback_eval) && asLogical(callback_eval)) {
        // TRUE means use built-in progress bar
        cb_eval_func = ggml_opt_epoch_callback_progress_bar;
    } else {
        g_callback_eval = NULL;
    }

    // Dropout: masks for the first training batch now (eval masks if the
    // epoch is evaluation only), the rest from the wrapping train callback.
    if (dropout != R_NilValue) {
        r_dropout_setup(dropout, &g_dropout);
        g_dropout.inner  = cb_train_func;
        cb_train_func    = r_dropout_callback;
        r_dropout_fill(&g_dropout, /*train =*/ split != 0);
        g_dropout_active = true;
    }

    // Per-batch statistics: outermost wrapper, so a tick lands right after
    // each batch's compute, before the progress bar / dropout resampling.
    if (batch_rec != R_NilValue) {
        g_batch_rec         = r_batch_rec_get(batch_rec);
        g_batch_inner_train = cb_train_func;
        g_batch_inner_eval  = cb_eval_func;
        cb_train_func       = r_batch_rec_callback;
        cb_eval_func        = r_batch_rec_callback;
    }

    // Run the epoch
    ggml_opt_epoch(opt_ctx, dataset, result_train, result_eval, split, cb_train_func, cb_eval_func);
    g_dropout_active = false;
    g_dropout.inner  = NULL;
    g_batch_rec         = NULL;
    g_batch_inner_train = NULL;
    g_batch_inner_eval  = NULL;

    // Release R callbacks
    if (g_callback_train != NULL && Rf_isFunction(g_callback_train)) {
        R_ReleaseObject(g_callback_train);
        g_callback_train = NULL;
    }
    if (g_callback_eval != NULL && Rf_isFunction(g_callback_eval)) {
        R_ReleaseObject(g_callback_eval);
        g_callback_eval = NULL;
    }

    return R_NilValue;
}

// ============================================================================
// LR-controllable optimizer context for R-side epoch loop
// ============================================================================

// Userdata for R-controlled LR: holds current optimizer params
// (updated by R between epochs via R_ggml_opt_set_lr)
typedef struct {
    struct ggml_opt_optimizer_params params;
} r_opt_lr_userdata;

// C callback: simply returns the stored params (R updates them between epochs)
static struct ggml_opt_optimizer_params r_opt_get_constant_lr(void * userdata) {
    r_opt_lr_userdata * ud = (r_opt_lr_userdata *)userdata;
    return ud->params;
}

// Finalizer: free userdata when external pointer is GC'd
static void r_opt_lr_userdata_finalizer(SEXP ptr) {
    void * ud = R_ExternalPtrAddr(ptr);
    if (ud != NULL) {
        free(ud);
        R_ClearExternalPtr(ptr);
    }
}

// Initialize optimizer context for R-side epoch loop.
// Returns a list: list(opt_ctx=<ptr>, lr_ud=<ptr>) so R can call R_ggml_opt_set_lr.
// Default LR is taken from ggml_opt_get_default_optimizer_params.
SEXP R_ggml_opt_init_for_fit(SEXP sched_ptr, SEXP loss_type, SEXP optimizer_type,
                              SEXP opt_period, SEXP ctx_compute_ptr,
                              SEXP inputs_ptr, SEXP outputs_ptr,
                              SEXP loss_mask_ne0, SEXP max_grad_norm, SEXP loss_ext) {
    ggml_backend_sched_t sched = (ggml_backend_sched_t)R_ExternalPtrAddr(sched_ptr);
    if (sched == NULL) error("Invalid scheduler pointer");

    enum ggml_opt_loss_type lt = (enum ggml_opt_loss_type)asInteger(loss_type);
    struct ggml_opt_params params = ggml_opt_default_params(sched, lt);
    params.optimizer = (enum ggml_opt_optimizer_type)asInteger(optimizer_type);
    params.opt_period = asInteger(opt_period);
    // Global-norm gradient clipping (ggmlR extension in ggml-opt); 0 = off.
    params.max_grad_norm = (float) asReal(max_grad_norm);
    // 0 keeps the per-datapoint weighted-MSE layout; a head's ne[0] selects
    // the per-output mask. Validated against outputs->ne[0] in ggml_opt_build.
    if (loss_mask_ne0 != R_NilValue) {
        params.loss_mask_ne0 = (int64_t)asReal(loss_mask_ne0);
    }

    if (ctx_compute_ptr != R_NilValue)
        params.ctx_compute = (struct ggml_context *)R_ExternalPtrAddr(ctx_compute_ptr);
    if (inputs_ptr != R_NilValue)
        params.inputs = (struct ggml_tensor *)R_ExternalPtrAddr(inputs_ptr);
    if (outputs_ptr != R_NilValue)
        params.outputs = (struct ggml_tensor *)R_ExternalPtrAddr(outputs_ptr);

    // Before the malloc below, so that an argument error cannot leak it.
    r_opt_loss_ext loss_ext_st;
    r_opt_apply_loss_ext(&params, loss_ext, 1, &loss_ext_st);

    // Allocate userdata with default LR from ggml defaults
    r_opt_lr_userdata * ud = (r_opt_lr_userdata *)malloc(sizeof(r_opt_lr_userdata));
    if (ud == NULL) error("Failed to allocate LR userdata");
    // Get default params (epoch=1 just to get defaults)
    int64_t dummy_epoch = 1;
    ud->params = ggml_opt_get_default_optimizer_params(&dummy_epoch);

    params.get_opt_pars    = r_opt_get_constant_lr;
    params.get_opt_pars_ud = ud;

    // Same as R_ggml_opt_init and the multi-head variant: apply the current
    // thread setting at init. The R-side epoch loop re-syncs per epoch on top
    // of this (see .ggml_sched_sync_threads).
    r_sched_sync_cpu_threads(sched);

    ggml_opt_context_t opt_ctx = ggml_opt_init(params);
    if (opt_ctx == NULL) {
        free(ud);
        r_opt_loss_ext_check_failure(&loss_ext_st);
        error("Failed to initialize optimizer context");
    }

    SEXP opt_ptr = PROTECT(R_MakeExternalPtr(opt_ctx, R_NilValue, R_NilValue));
    SEXP ud_ptr  = PROTECT(R_MakeExternalPtr(ud, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ud_ptr, r_opt_lr_userdata_finalizer, TRUE);

    SEXP result = PROTECT(allocVector(VECSXP, 2));
    SEXP names  = PROTECT(allocVector(STRSXP, 2));
    SET_VECTOR_ELT(result, 0, opt_ptr);
    SET_VECTOR_ELT(result, 1, ud_ptr);
    SET_STRING_ELT(names, 0, mkChar("opt_ctx"));
    SET_STRING_ELT(names, 1, mkChar("lr_ud"));
    setAttrib(result, R_NamesSymbol, names);

    UNPROTECT(4);
    return result;
}

// Multi-output counterpart of R_ggml_opt_init_for_fit: initialize an optimizer
// context with several output heads for an R-side epoch loop.
//
// Same contract as the single-head version -- the returned lr_ud drives
// r_opt_get_constant_lr, so callbacks can change the learning rate between
// epochs -- plus the per-head parameters R_ggml_opt_fit_multi sets internally:
// loss types, head weights and the offset of each head inside a label row.
SEXP R_ggml_opt_init_for_fit_multi(SEXP sched_ptr, SEXP loss_types, SEXP loss_weights,
                                   SEXP labels_offs, SEXP optimizer_type, SEXP opt_period,
                                   SEXP ctx_compute_ptr, SEXP inputs_ptr, SEXP outputs_list,
                                   SEXP max_grad_norm, SEXP loss_ext) {
    ggml_backend_sched_t sched = (ggml_backend_sched_t) r_ptr_required(sched_ptr, "scheduler");

    if (TYPEOF(outputs_list) != VECSXP) {
        error("outputs must be a list of tensor pointers");
    }
    const int n_head = LENGTH(outputs_list);
    if (n_head < 1) {
        error("outputs must contain at least one output head");
    }
    if (n_head > R_OPT_MAX_HEADS) {
        error("too many output heads: %d (max %d)", n_head, R_OPT_MAX_HEADS);
    }
    if (LENGTH(loss_types) != n_head) {
        error("loss must have one entry per output head (%d given, %d expected)",
              LENGTH(loss_types), n_head);
    }
    if (LENGTH(loss_weights) != n_head) {
        error("loss_weights must have one entry per output head (%d given, %d expected)",
              LENGTH(loss_weights), n_head);
    }
    if (LENGTH(labels_offs) != n_head) {
        error("labels_offs must have one entry per output head (%d given, %d expected)",
              LENGTH(labels_offs), n_head);
    }

    struct ggml_tensor * outs[R_OPT_MAX_HEADS];
    enum ggml_opt_loss_type lts[R_OPT_MAX_HEADS];
    float                   lws[R_OPT_MAX_HEADS];
    int64_t                 offs[R_OPT_MAX_HEADS];

    for (int i = 0; i < n_head; ++i) {
        outs[i] = (struct ggml_tensor *) r_ptr_required(VECTOR_ELT(outputs_list, i), "output tensor");
        lts[i]  = (enum ggml_opt_loss_type) INTEGER(loss_types)[i];
        lws[i]  = (float) REAL(loss_weights)[i];
        offs[i] = (int64_t) REAL(labels_offs)[i];
    }

    struct ggml_opt_params params = ggml_opt_default_params_multi(sched, n_head, lts, lws);
    params.optimizer  = (enum ggml_opt_optimizer_type) asInteger(optimizer_type);
    params.opt_period = asInteger(opt_period);
    params.max_grad_norm = (float) asReal(max_grad_norm);

    if (ctx_compute_ptr != R_NilValue)
        params.ctx_compute = (struct ggml_context *) r_ptr_required(ctx_compute_ptr, "compute context");
    if (inputs_ptr != R_NilValue)
        params.inputs = (struct ggml_tensor *) r_ptr_required(inputs_ptr, "inputs tensor");
    params.outputs_multi = outs;

    // Before the malloc below, so that an argument error cannot leak it.
    r_opt_loss_ext loss_ext_st;
    r_opt_apply_loss_ext(&params, loss_ext, n_head, &loss_ext_st);

    // Same LR userdata as the single-head path, so ggml_opt_set_lr() works here.
    r_opt_lr_userdata * ud = (r_opt_lr_userdata *) malloc(sizeof(r_opt_lr_userdata));
    if (ud == NULL) error("Failed to allocate LR userdata");
    int64_t dummy_epoch = 1;
    ud->params = ggml_opt_get_default_optimizer_params(&dummy_epoch);

    params.get_opt_pars    = r_opt_get_constant_lr;
    params.get_opt_pars_ud = ud;

    ggml_opt_context_t opt_ctx = ggml_opt_init(params);
    if (opt_ctx == NULL) {
        free(ud);
        r_opt_loss_ext_check_failure(&loss_ext_st);
        error("Failed to initialize optimizer context");
    }

    // Where each head's labels sit in a dataset label row. ggml_opt_fit_multi()
    // does this itself; driving ggml_opt_epoch from R means doing it here.
    ggml_opt_set_labels_offs(opt_ctx, n_head, offs);

    // The CPU backend's thread count is set at init in the single-head path via
    // ggml_opt_fit; an R-side loop never goes through it, so sync it here.
    r_sched_sync_cpu_threads(sched);

    SEXP opt_ptr = PROTECT(R_MakeExternalPtr(opt_ctx, R_NilValue, R_NilValue));
    SEXP ud_ptr  = PROTECT(R_MakeExternalPtr(ud, R_NilValue, R_NilValue));
    R_RegisterCFinalizerEx(ud_ptr, r_opt_lr_userdata_finalizer, TRUE);

    SEXP result = PROTECT(allocVector(VECSXP, 2));
    SEXP names  = PROTECT(allocVector(STRSXP, 2));
    SET_VECTOR_ELT(result, 0, opt_ptr);
    SET_VECTOR_ELT(result, 1, ud_ptr);
    SET_STRING_ELT(names, 0, mkChar("opt_ctx"));
    SET_STRING_ELT(names, 1, mkChar("lr_ud"));
    setAttrib(result, R_NamesSymbol, names);

    UNPROTECT(4);
    return result;
}

// Update learning rate in the userdata (called between epochs from R).
// adamw_lr: new AdamW LR (NA to keep current)
// sgd_lr:   new SGD LR (NA to keep current)
SEXP R_ggml_opt_set_lr(SEXP ud_ptr, SEXP adamw_lr, SEXP sgd_lr) {
    r_opt_lr_userdata * ud = (r_opt_lr_userdata *)R_ExternalPtrAddr(ud_ptr);
    if (ud == NULL) error("Invalid LR userdata pointer");

    if (!ISNA(asReal(adamw_lr)))
        ud->params.adamw.alpha = (float)asReal(adamw_lr);
    if (!ISNA(asReal(sgd_lr)))
        ud->params.sgd.alpha = (float)asReal(sgd_lr);

    return R_NilValue;
}

// Set decoupled weight decay in the userdata, for AdamW and SGD alike. ggml
// applies it to parameter tensors only, so a frozen weight -- never marked as a
// parameter -- is not decayed. ggml asserts 0 <= wd <= 1; R checks that first.
SEXP R_ggml_opt_set_wd(SEXP ud_ptr, SEXP wd) {
    r_opt_lr_userdata * ud = (r_opt_lr_userdata *)R_ExternalPtrAddr(ud_ptr);
    if (ud == NULL) error("Invalid LR userdata pointer");

    ud->params.adamw.wd = (float)asReal(wd);
    ud->params.sgd.wd   = (float)asReal(wd);

    return R_NilValue;
}

// Get current LR from userdata
SEXP R_ggml_opt_get_lr(SEXP ud_ptr) {
    r_opt_lr_userdata * ud = (r_opt_lr_userdata *)R_ExternalPtrAddr(ud_ptr);
    if (ud == NULL) error("Invalid LR userdata pointer");

    SEXP result = PROTECT(allocVector(REALSXP, 2));
    SEXP names  = PROTECT(allocVector(STRSXP, 2));
    REAL(result)[0] = (double)ud->params.adamw.alpha;
    REAL(result)[1] = (double)ud->params.sgd.alpha;
    SET_STRING_ELT(names, 0, mkChar("adamw"));
    SET_STRING_ELT(names, 1, mkChar("sgd"));
    setAttrib(result, R_NamesSymbol, names);
    UNPROTECT(2);
    return result;
}

// ============================================================================
// Optimizer state for checkpoint/resume (ggml_trainer $opt_state()).
// R does all validation first (names, shapes, types, opt_i); these only move
// data. iter travels as double: R integers are 32-bit.
// ============================================================================

// Every optimizer hyperparameter held in the userdata.
SEXP R_ggml_opt_get_params(SEXP ud_ptr) {
    r_opt_lr_userdata * ud = (r_opt_lr_userdata *)R_ExternalPtrAddr(ud_ptr);
    if (ud == NULL) error("Invalid LR userdata pointer");

    const char * nm[] = { "adamw_alpha", "adamw_beta1", "adamw_beta2", "adamw_eps",
                          "adamw_wd", "sgd_alpha", "sgd_wd" };
    const double val[] = { ud->params.adamw.alpha, ud->params.adamw.beta1,
                           ud->params.adamw.beta2, ud->params.adamw.eps,
                           ud->params.adamw.wd, ud->params.sgd.alpha, ud->params.sgd.wd };
    SEXP result = PROTECT(allocVector(REALSXP, 7));
    SEXP names  = PROTECT(allocVector(STRSXP, 7));
    for (int i = 0; i < 7; i++) {
        REAL(result)[i] = val[i];
        SET_STRING_ELT(names, i, mkChar(nm[i]));
    }
    setAttrib(result, R_NamesSymbol, names);
    UNPROTECT(2);
    return result;
}

SEXP R_ggml_opt_state_ready(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t) r_ptr_required(opt_ctx_ptr, "optimizer context");
    return ScalarLogical(ggml_opt_state_ready(opt_ctx));
}

SEXP R_ggml_opt_get_iter(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t) r_ptr_required(opt_ctx_ptr, "optimizer context");
    return ScalarReal((double) ggml_opt_get_iter(opt_ctx));
}

SEXP R_ggml_opt_set_iter(SEXP opt_ctx_ptr, SEXP iter) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t) r_ptr_required(opt_ctx_ptr, "optimizer context");
    const double it = asReal(iter);
    // 2^53: the largest range where a double holds every integer exactly.
    if (!R_FINITE(it) || it < 1.0 || it != floor(it) || it > 9007199254740992.0)
        error("'iter' must be a whole number >= 1");
    if (!ggml_opt_set_iter(opt_ctx, (int64_t) it))
        error("optimizer context is not ready: its optimizer graph or momenta are not allocated");
    return R_NilValue;
}

SEXP R_ggml_opt_get_opt_i(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t) r_ptr_required(opt_ctx_ptr, "optimizer context");
    return ScalarInteger((int) ggml_opt_get_opt_i(opt_ctx));
}

// One entry per parameter slot that has moments:
// list(slot = <0-based int>, name = <chr>, type = <chr>, ne = <n x 5 double matrix>)
SEXP R_ggml_opt_momenta_info(SEXP opt_ctx_ptr) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t) r_ptr_required(opt_ctx_ptr, "optimizer context");
    const int64_t n_slots = ggml_opt_n_momenta(opt_ctx);

    int n = 0;
    for (int64_t i = 0; i < n_slots; i++) {
        struct ggml_tensor * p, * m, * v;
        if (ggml_opt_momenta(opt_ctx, i, &p, &m, &v)) n++;
    }

    SEXP slot = PROTECT(allocVector(INTSXP, n));
    SEXP name = PROTECT(allocVector(STRSXP, n));
    SEXP type = PROTECT(allocVector(STRSXP, n));
    SEXP ne   = PROTECT(allocMatrix(REALSXP, n, GGML_MAX_DIMS));
    int k = 0;
    for (int64_t i = 0; i < n_slots; i++) {
        struct ggml_tensor * p, * m, * v;
        if (!ggml_opt_momenta(opt_ctx, i, &p, &m, &v)) continue; // not a parameter
        INTEGER(slot)[k] = (int) i;
        SET_STRING_ELT(name, k, mkChar(p->name));
        SET_STRING_ELT(type, k, mkChar(ggml_type_name(p->type)));
        for (int d = 0; d < GGML_MAX_DIMS; d++) REAL(ne)[k + (R_xlen_t) n * d] = (double) p->ne[d];
        k++;
    }

    SEXP result = PROTECT(allocVector(VECSXP, 4));
    SEXP names  = PROTECT(allocVector(STRSXP, 4));
    SET_VECTOR_ELT(result, 0, slot); SET_STRING_ELT(names, 0, mkChar("slot"));
    SET_VECTOR_ELT(result, 1, name); SET_STRING_ELT(names, 1, mkChar("name"));
    SET_VECTOR_ELT(result, 2, type); SET_STRING_ELT(names, 2, mkChar("type"));
    SET_VECTOR_ELT(result, 3, ne);   SET_STRING_ELT(names, 3, mkChar("ne"));
    setAttrib(result, R_NamesSymbol, names);
    UNPROTECT(6);
    return result;
}

static void r_opt_slot(SEXP opt_ctx_ptr, SEXP slot, struct ggml_tensor ** m, struct ggml_tensor ** v) {
    ggml_opt_context_t opt_ctx = (ggml_opt_context_t) r_ptr_required(opt_ctx_ptr, "optimizer context");
    struct ggml_tensor * p;
    if (!ggml_opt_momenta(opt_ctx, (int64_t) asInteger(slot), &p, m, v))
        error("slot %d has no optimizer moments", asInteger(slot));
    if ((*m)->type != GGML_TYPE_F32 || (*v)->type != GGML_TYPE_F32)
        error("optimizer moments are not F32");
}

SEXP R_ggml_opt_get_momenta(SEXP opt_ctx_ptr, SEXP slot) {
    struct ggml_tensor * m, * v;
    r_opt_slot(opt_ctx_ptr, slot, &m, &v);
    const R_xlen_t n = (R_xlen_t) ggml_nelements(m);
    float * tmp = (float *) R_alloc(n, sizeof(float));

    SEXP rm = PROTECT(allocVector(REALSXP, n));
    SEXP rv = PROTECT(allocVector(REALSXP, n));
    ggml_backend_tensor_get(m, tmp, 0, ggml_nbytes(m));
    for (R_xlen_t i = 0; i < n; i++) REAL(rm)[i] = (double) tmp[i];
    ggml_backend_tensor_get(v, tmp, 0, ggml_nbytes(v));
    for (R_xlen_t i = 0; i < n; i++) REAL(rv)[i] = (double) tmp[i];

    SEXP result = PROTECT(allocVector(VECSXP, 2));
    SEXP names  = PROTECT(allocVector(STRSXP, 2));
    SET_VECTOR_ELT(result, 0, rm); SET_STRING_ELT(names, 0, mkChar("m"));
    SET_VECTOR_ELT(result, 1, rv); SET_STRING_ELT(names, 1, mkChar("v"));
    setAttrib(result, R_NamesSymbol, names);
    UNPROTECT(4);
    return result;
}

SEXP R_ggml_opt_set_momenta(SEXP opt_ctx_ptr, SEXP slot, SEXP rm, SEXP rv) {
    struct ggml_tensor * m, * v;
    r_opt_slot(opt_ctx_ptr, slot, &m, &v);
    const R_xlen_t n = (R_xlen_t) ggml_nelements(m);
    if (TYPEOF(rm) != REALSXP || TYPEOF(rv) != REALSXP || XLENGTH(rm) != n || XLENGTH(rv) != n)
        error("moments for slot %d must be double vectors of length %.0f",
              asInteger(slot), (double) n);
    float * tmp = (float *) R_alloc(n, sizeof(float));

    for (R_xlen_t i = 0; i < n; i++) tmp[i] = (float) REAL(rm)[i];
    ggml_backend_tensor_set(m, tmp, 0, ggml_nbytes(m));
    for (R_xlen_t i = 0; i < n; i++) tmp[i] = (float) REAL(rv)[i];
    ggml_backend_tensor_set(v, tmp, 0, ggml_nbytes(v));
    return R_NilValue;
}

// Re-apply the current ggmlR thread setting to the scheduler's CPU backends.
//
// Every ggml_backend_cpu_init() already sets the thread count when the backend
// is created, so this only matters when ggml_set_n_threads() is called later:
// the single C entry points (R_ggml_opt_fit, R_ggml_opt_fit_multi) sync once
// before their loop, but an R-side epoch loop has no such moment. Calling this
// per epoch means a thread count changed mid-training is picked up rather than
// silently ignored.
SEXP R_ggml_sched_sync_threads(SEXP sched_ptr) {
    ggml_backend_sched_t sched = (ggml_backend_sched_t) r_ptr_required(sched_ptr, "scheduler");
    r_sched_sync_cpu_threads(sched);
    return R_NilValue;
}

// ============================================================================
// Image augmentation kernels (ggml_augment_*, ggml_fit(augment = )).
//
// R draws every random number (so set.seed() and the draw order stay in R);
// these only move data by the per-sample parameters they are given.
// Arrays are R's [N, H, W, C], column-major: element (n, h, w, c) sits at
//   n + N * (h + H * (w + W * c)).
// Loops run c, w, h outermost and n innermost, so writes are contiguous.
// ============================================================================

static void r_aug_dims(SEXP x, int * N, int * H, int * W, int * C) {
    SEXP d = Rf_getAttrib(x, R_DimSymbol);
    if ((TYPEOF(x) != REALSXP && TYPEOF(x) != INTSXP) || Rf_length(d) != 4)
        error("augment: x must be a numeric array [N, H, W, C]");
    *N = INTEGER(d)[0]; *H = INTEGER(d)[1]; *W = INTEGER(d)[2]; *C = INTEGER(d)[3];
}

static SEXP r_aug_like(SEXP x) {
    SEXP out = PROTECT(allocVector(TYPEOF(x), XLENGTH(x)));
    Rf_setAttrib(out, R_DimSymbol, Rf_getAttrib(x, R_DimSymbol));
    UNPROTECT(1);
    return out;
}

// The loop bodies are written once per element type through these macros, with
// the data pointers taken once: REAL()/INTEGER() are function calls in package
// code, and calling them per element cost several times the copy itself.
// SRC_HW(n, h, w) sets sh/sw (the source pixel) or `continue`s after writing 0.

#define R_AUG_LOOP(T, xp, op, SRC_HW)                                               \
    for (int c = 0; c < C; c++)                                                     \
    for (int w = 0; w < W; w++)                                                     \
    for (int h = 0; h < H; h++) {                                                   \
        T * dst = (op) + (R_xlen_t) N * (h + (R_xlen_t) H * (w + (R_xlen_t) W * c)); \
        for (int n = 0; n < N; n++) {                                               \
            int sh, sw;                                                             \
            SRC_HW                                                                  \
            dst[n] = (xp)[n + (R_xlen_t) N * (sh + (R_xlen_t) H * (sw + (R_xlen_t) W * c))]; \
        }                                                                           \
    }

#define R_AUG_DISPATCH(SRC_HW)                                                      \
    if (TYPEOF(x) == REALSXP) {                                                     \
        const double * xp = REAL(x); double * op = REAL(out);                       \
        R_AUG_LOOP(double, xp, op, SRC_HW)                                          \
    } else {                                                                        \
        const int * xp = INTEGER(x); int * op = INTEGER(out);                       \
        R_AUG_LOOP(int, xp, op, SRC_HW)                                             \
    }

// flip_h / flip_v: logical (or NULL = none) of length N.
SEXP R_aug_flip(SEXP x, SEXP flip_h, SEXP flip_v) {
    int N, H, W, C;
    r_aug_dims(x, &N, &H, &W, &C);
    const int * fh = flip_h == R_NilValue ? NULL : LOGICAL(flip_h);
    const int * fv = flip_v == R_NilValue ? NULL : LOGICAL(flip_v);
    if ((fh && Rf_length(flip_h) != N) || (fv && Rf_length(flip_v) != N))
        error("augment: flip selections must have length N");
    SEXP out = PROTECT(r_aug_like(x));
    R_AUG_DISPATCH(
        sh = (fv && fv[n] == TRUE) ? H - 1 - h : h;
        sw = (fh && fh[n] == TRUE) ? W - 1 - w : w;
    )
    UNPROTECT(1);
    return out;
}

// dy, dx: integer offsets in [0, 2 * padding] per sample. Output (h, w) reads
// input (h + dy - padding, w + dx - padding), zero outside the image.
SEXP R_aug_crop(SEXP x, SEXP dy, SEXP dx, SEXP padding) {
    int N, H, W, C;
    r_aug_dims(x, &N, &H, &W, &C);
    const int p = asInteger(padding);
    if (TYPEOF(dy) != INTSXP || TYPEOF(dx) != INTSXP || Rf_length(dy) != N || Rf_length(dx) != N)
        error("augment: crop offsets must be integer vectors of length N");
    const int * oy = INTEGER(dy);
    const int * ox = INTEGER(dx);
    SEXP out = PROTECT(r_aug_like(x));
    R_AUG_DISPATCH(
        sh = h + oy[n] - p;
        sw = w + ox[n] - p;
        if (sh < 0 || sh >= H || sw < 0 || sw >= W) { dst[n] = 0; continue; }
    )
    UNPROTECT(1);
    return out;
}

// k: integer quarter turns (0..3) per sample, counter-clockwise; H == W unless
// every k is even (checked). new(i, j) =
//   k=0: old(i, j)   k=1: old(j, W-1-i)   k=2: old(H-1-i, W-1-j)   k=3: old(H-1-j, i)
SEXP R_aug_rotate(SEXP x, SEXP k) {
    int N, H, W, C;
    r_aug_dims(x, &N, &H, &W, &C);
    if (TYPEOF(k) != INTSXP || Rf_length(k) != N)
        error("augment: k must be an integer vector of length N");
    const int * kk = INTEGER(k);
    for (int n = 0; n < N; n++) {
        if (kk[n] < 0 || kk[n] > 3) error("augment: k must be in 0:3");
        if ((kk[n] & 1) && H != W) error("augment: odd k needs square images");
    }
    SEXP out = PROTECT(r_aug_like(x));
    R_AUG_DISPATCH(
        switch (kk[n]) {
            case 0:  sh = h;         sw = w;         break;
            case 1:  sh = w;         sw = W - 1 - h; break;
            case 2:  sh = H - 1 - h; sw = W - 1 - w; break;
            default: sh = H - 1 - w; sw = h;         break;
        }
    )
    UNPROTECT(1);
    return out;
}

#undef R_AUG_DISPATCH
#undef R_AUG_LOOP

// ggml_fit(augment = ): the epoch's layout changes without R's aperm.
// flat: double, [stride, ndata] column-major (ggml layout), the image occupying
// the first W*H*C values of each sample as (w, h, c), w fastest.
// idx: 1-based samples. Gather returns R array [n, H, W, C] (double).
SEXP R_aug_gather(SEXP flat, SEXP stride, SEXP shape_hwc, SEXP idx) {
    const R_xlen_t st = (R_xlen_t) asReal(stride);
    const int H = INTEGER(shape_hwc)[0], W = INTEGER(shape_hwc)[1], C = INTEGER(shape_hwc)[2];
    const int n = Rf_length(idx);
    if (TYPEOF(flat) != REALSXP || TYPEOF(idx) != INTSXP) error("augment: bad gather arguments");
    const R_xlen_t ndata = XLENGTH(flat) / st;
    const int * ix = INTEGER(idx);
    for (int k = 0; k < n; k++)
        if (ix[k] < 1 || ix[k] > ndata) error("augment: sample index %d out of range", ix[k]);
    SEXP out = PROTECT(allocVector(REALSXP, (R_xlen_t) n * H * W * C));
    SEXP dim = PROTECT(allocVector(INTSXP, 4));
    INTEGER(dim)[0] = n; INTEGER(dim)[1] = H; INTEGER(dim)[2] = W; INTEGER(dim)[3] = C;
    Rf_setAttrib(out, R_DimSymbol, dim);
    const double * src = REAL(flat);
    double * dst = REAL(out);
    for (int k = 0; k < n; k++) {
        const double * s = src + (R_xlen_t) (ix[k] - 1) * st;
        for (int c = 0; c < C; c++)
        for (int h = 0; h < H; h++)
        for (int w = 0; w < W; w++)
            dst[k + (R_xlen_t) n * (h + (R_xlen_t) H * (w + (R_xlen_t) W * c))] =
                s[w + (R_xlen_t) W * (h + (R_xlen_t) H * c)];
    }
    UNPROTECT(2);
    return out;
}

// Scatter: a copy of flat with the images of samples idx replaced by xa
// ([n, H, W, C], double); flat itself is not modified.
SEXP R_aug_scatter(SEXP flat, SEXP stride, SEXP shape_hwc, SEXP idx, SEXP xa) {
    const R_xlen_t st = (R_xlen_t) asReal(stride);
    const int H = INTEGER(shape_hwc)[0], W = INTEGER(shape_hwc)[1], C = INTEGER(shape_hwc)[2];
    const int n = Rf_length(idx);
    if (TYPEOF(flat) != REALSXP || TYPEOF(idx) != INTSXP || TYPEOF(xa) != REALSXP ||
        XLENGTH(xa) != (R_xlen_t) n * H * W * C)
        error("augment: bad scatter arguments");
    const R_xlen_t ndata = XLENGTH(flat) / st;
    const int * ix = INTEGER(idx);
    for (int k = 0; k < n; k++)
        if (ix[k] < 1 || ix[k] > ndata) error("augment: sample index %d out of range", ix[k]);
    SEXP out = PROTECT(allocVector(REALSXP, XLENGTH(flat)));
    memcpy(REAL(out), REAL(flat), (size_t) XLENGTH(flat) * sizeof(double));
    const double * a = REAL(xa);
    double * dst = REAL(out);
    for (int k = 0; k < n; k++) {
        double * d = dst + (R_xlen_t) (ix[k] - 1) * st;
        for (int c = 0; c < C; c++)
        for (int h = 0; h < H; h++)
        for (int w = 0; w < W; w++)
            d[w + (R_xlen_t) W * (h + (R_xlen_t) H * c)] =
                a[k + (R_xlen_t) n * (h + (R_xlen_t) H * (w + (R_xlen_t) W * c))];
    }
    UNPROTECT(1);
    return out;
}
