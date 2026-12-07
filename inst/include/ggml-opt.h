// This file contains functionality for training models using GGML.
// It is not strictly needed vs. just vanilla GGML but it provides a more high-level interface for common needs such as datasets.
// At the bottom of this file especially there are relatively high-level functions that are suitable use or adaptation in user code.
//
// Module maintainer: Johannes Gäßler (@JohannesGaessler, johannesg@5d6.de)

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <stdint.h>

#ifdef  __cplusplus
extern "C" {
#endif

    struct ggml_opt_dataset;
    struct ggml_opt_context;
    struct ggml_opt_result;

    typedef struct ggml_opt_dataset * ggml_opt_dataset_t;
    typedef struct ggml_opt_context * ggml_opt_context_t;
    typedef struct ggml_opt_result  * ggml_opt_result_t;

    // ====== Loss ======

    // built-in loss types, i.e. the built-in quantities minimized by the optimizer
    // custom loss types can be defined via mean or sum which simply reduce the outputs for all datapoints to a single value
    enum ggml_opt_loss_type {
        GGML_OPT_LOSS_TYPE_MEAN,
        GGML_OPT_LOSS_TYPE_SUM,
        GGML_OPT_LOSS_TYPE_CROSS_ENTROPY,
        GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR,
        GGML_OPT_LOSS_TYPE_WEIGHTED_MEAN_SQUARED_ERROR, // per-datapoint weighted MSE (ggmlR extension)
        GGML_OPT_LOSS_TYPE_MEAN_ABSOLUTE_ERROR,         // MAE / L1 (ggmlR extension)
        GGML_OPT_LOSS_TYPE_HUBER,                       // Huber / smooth L1, delta = 1 (ggmlR extension)
        GGML_OPT_LOSS_TYPE_BINARY_CROSS_ENTROPY,        // per-element binary CE (ggmlR extension)
        // Class-index labels (ggmlR extension). Internal representation: the
        // dataset stores the 0-based index as an F32 value, one per output row
        // ([rows_per_datapoint, nbatch]); the graph casts it to I32 once and
        // feeds ggml_cross_entropy_loss_ext() and the accuracy count. F32 is
        // used only because a dataset holds a single label type shared by all
        // heads; when mixed-type datasets exist the cast node simply goes away.
        // PRECONDITION for direct C callers: every label is an integer in
        // [0, C) (C = ne[0] of the head's output, C <= 2^24). The R API checks
        // this before data reaches the dataset. An out-of-range value cannot
        // make the loss kernel read out of bounds (that row contributes 0),
        // but NaN / non-integer / huge values give an unspecified index in the
        // float->int cast, which then only affects the accuracy count: such a
        // row counts as a wrong prediction, so a direct C caller feeding bad
        // labels gets a silently too-low accuracy (no warning is raised).
        GGML_OPT_LOSS_TYPE_SPARSE_CROSS_ENTROPY,
        // Loss built by the caller through ggml_opt_params::custom_build
        // (ggmlR extension). Static graphs only.
        GGML_OPT_LOSS_TYPE_CUSTOM,
    };

    // Custom loss builder (ggmlR extension), for GGML_OPT_LOSS_TYPE_CUSTOM heads.
    //
    // Called once per CUSTOM head during ggml_opt_init(), on the calling thread,
    // and never again: the training, gradient and evaluation graphs are all
    // derived from the forward graph it contributes to. It must therefore be
    // pure (no side effects, no state kept between calls).
    //
    //   ctx      metadata-only context (no_alloc) for the loss nodes; its size
    //            is custom_max_nodes tensors. Intermediate nodes are allocated
    //            by the backend scheduler like every other graph node.
    //   outputs  the head's output tensor
    //   labels   F32 tensor with the shape of outputs, filled from the dataset
    //            for every batch (statically allocated by ggml-opt)
    //   head     head index
    //
    // Must return a scalar F32 tensor created in ctx, or NULL on failure
    // (ggml_opt_init then returns NULL). The returned value is used as is:
    // the reduction over the batch (mean or sum) is entirely the caller's
    // choice; ggml-opt only divides by opt_period, as for the built-in losses.
    typedef struct ggml_tensor * (*ggml_opt_custom_loss_build_t)(
            struct ggml_context * ctx,
            struct ggml_tensor  * outputs,
            struct ggml_tensor  * labels,
            int64_t               head,
            void                * userdata);

    // ====== Dataset ======

    GGML_API ggml_opt_dataset_t ggml_opt_dataset_init(
            enum ggml_type type_data,    // the type for the internal data tensor
            enum ggml_type type_label,   // the type for the internal labels tensor
            int64_t        ne_datapoint, // number of elements per datapoint
            int64_t        ne_label,     // number of elements per label
            int64_t        ndata,        // total number of datapoints/labels
            int64_t        ndata_shard); // number of datapoints/labels per shard (unit at which the dataset is shuffled/copied)
    GGML_API void ggml_opt_dataset_free(ggml_opt_dataset_t dataset);

    // get underlying tensors that store the data
    GGML_API int64_t              ggml_opt_dataset_ndata (ggml_opt_dataset_t dataset);
    // ggmlR extension (DIVERGENCE): shard permutation (length = number of shards) and shard size
    GGML_API const int64_t *      ggml_opt_dataset_permutation (ggml_opt_dataset_t dataset, int64_t * n);
    GGML_API int64_t              ggml_opt_dataset_ndata_shard (ggml_opt_dataset_t dataset);
    GGML_API struct ggml_tensor * ggml_opt_dataset_data  (ggml_opt_dataset_t dataset); // shape = [ne_datapoint, ndata]
    GGML_API struct ggml_tensor * ggml_opt_dataset_labels(ggml_opt_dataset_t dataset); // shape = [nd_label,     ndata]

    // Loss weights for WEIGHTED_MEAN_SQUARED_ERROR, lazily allocated on the
    // first call (ggmlR extension); shape = [ne0, ndata].
    //   ne0 == 1        : one weight per datapoint, broadcast over the outputs.
    //   ne0 == ne_label : a mask with one weight per output element.
    // Only those two widths are accepted at the graph boundary. Calling this
    // again with a different ne0 than the allocation is an error rather than a
    // silent return of the cached tensor: the shapes stay broadcastable, so a
    // mismatch would otherwise build a mathematically wrong loss unnoticed.
    GGML_API struct ggml_tensor * ggml_opt_dataset_weights(ggml_opt_dataset_t dataset, int64_t ne0);

    // shuffle idata first datapoints from dataset with RNG from opt_ctx, shuffle all datapoints if idata is negative
    GGML_API void ggml_opt_dataset_shuffle(ggml_opt_context_t opt_ctx, ggml_opt_dataset_t dataset, int64_t idata);

    // ggmlR extension (DIVERGENCE): seed the shuffle RNG used by
    // ggml_opt_dataset_shuffle(). Unseeded contexts keep upstream's fixed seed
    // (5489). The flag is per context and is not cleared by ggml_opt_reset().
    GGML_API void ggml_opt_set_rng_seed(ggml_opt_context_t opt_ctx, uint32_t seed);
    GGML_API bool ggml_opt_rng_seeded  (ggml_opt_context_t opt_ctx);

    // ggmlR extension (DIVERGENCE): checkpoint/resume. The shuffle RNG state as
    // text (returns its length; writes at most cap-1 chars + NUL when buf is
    // not NULL), put back with its seeded flag; false on an unreadable state.
    // The dataset permutation, set only to a permutation of 0..n-1 of its own
    // length (false otherwise, nothing changed).
    GGML_API size_t ggml_opt_rng_state_get(ggml_opt_context_t opt_ctx, char * buf, size_t cap);
    GGML_API bool   ggml_opt_rng_state_set(ggml_opt_context_t opt_ctx, const char * state, bool seeded);
    GGML_API bool   ggml_opt_dataset_set_permutation(ggml_opt_dataset_t dataset, const int64_t * perm, int64_t n);

    // get batch at position ibatch from dataset and copy the data to data_batch and labels_batch
    GGML_API void ggml_opt_dataset_get_batch(
            ggml_opt_dataset_t   dataset,
            struct ggml_tensor * data_batch,   // shape = [ne_datapoint, ndata_batch]
            struct ggml_tensor * labels_batch, // shape = [ne_label,     ndata_batch]
            int64_t              ibatch);
    // as ggml_opt_dataset_get_batch, but copies only one output head's slice of
    // the labels (ggmlR multi-loss extension). The dataset's labels hold all
    // heads concatenated along ne[0]: head i occupies columns
    // [labels_off, labels_off + labels_batch->ne[0]) of every label row.
    // The heads share the dataset's datapoints, permutation and shards, so the
    // batch composition matches ggml_opt_dataset_get_batch exactly.
    GGML_API void ggml_opt_dataset_get_batch_head(
            ggml_opt_dataset_t   dataset,
            struct ggml_tensor * data_batch,   // shape = [ne_datapoint, ndata_batch], may be NULL to copy labels only
            struct ggml_tensor * labels_batch, // shape = [ne_label_head, ndata_batch]
            int64_t              labels_off,   // offset of this head within a label row, in elements
            int64_t              ibatch);
    GGML_API void ggml_opt_dataset_get_batch_host(
            ggml_opt_dataset_t   dataset,
            void               * data_batch,
            size_t               nb_data_batch,
            void               * labels_batch,
            int64_t              ibatch);
    // copy weights batch using the same permutation/ibatch as ggml_opt_dataset_get_batch (ggmlR extension)
    GGML_API void ggml_opt_dataset_get_batch_weights(
            ggml_opt_dataset_t   dataset,
            struct ggml_tensor * weights_batch, // shape = [ne0, ndata_batch], ne0 as allocated
            int64_t              ibatch);

    // ====== Model / Context ======

    enum ggml_opt_build_type {
        GGML_OPT_BUILD_TYPE_FORWARD = 10,
        GGML_OPT_BUILD_TYPE_GRAD    = 20,
        GGML_OPT_BUILD_TYPE_OPT     = 30,
    };

    enum ggml_opt_optimizer_type {
        GGML_OPT_OPTIMIZER_TYPE_ADAMW,
        GGML_OPT_OPTIMIZER_TYPE_SGD,

        GGML_OPT_OPTIMIZER_TYPE_COUNT
    };

    // parameters that control which optimizer is used and how said optimizer tries to find the minimal loss
    struct ggml_opt_optimizer_params {
        struct {
            float alpha; // learning rate
            float beta1; // first AdamW momentum
            float beta2; // second AdamW momentum
            float eps;   // epsilon for numerical stability
            float wd;    // weight decay - 0.0f to disable
        } adamw;
        struct {
            float alpha; // learning rate
            float wd;    // weight decay
        } sgd;
    };

    // callback to calculate optimizer parameters prior to a backward pass
    // userdata can be used to pass arbitrary data
    typedef struct ggml_opt_optimizer_params (*ggml_opt_get_optimizer_params)(void * userdata);

    // returns the default optimizer params (constant, hard-coded values)
    // userdata is not used
    GGML_API struct ggml_opt_optimizer_params ggml_opt_get_default_optimizer_params(void * userdata);

    // casts userdata to ggml_opt_optimizer_params and returns it
    GGML_API struct ggml_opt_optimizer_params ggml_opt_get_constant_optimizer_params(void * userdata);

    // parameters for initializing a new optimization context
    // ggmlR (DIVERGENCE): layout version of struct ggml_opt_params, bumped
    // whenever ggmlR appends fields. 1 = up to max_grad_norm; 2 = + per-head
    // label_smoothing / focal_gamma / focal_alpha(_n) and the custom-loss
    // builder (custom_build, custom_build_ud, custom_max_nodes).
    // Always obtain the struct from ggml_opt_default_params*().
#define GGMLR_OPT_PARAMS_VERSION 2

    struct ggml_opt_params {
        ggml_backend_sched_t backend_sched; // defines which backends are used to construct the compute graphs

        // by default the forward graph needs to be reconstructed for each eval
        // if ctx_compute, inputs, and outputs are set the graphs are instead allocated statically
        struct ggml_context * ctx_compute;
        struct ggml_tensor  * inputs;
        struct ggml_tensor  * outputs;

        enum ggml_opt_loss_type  loss_type;
        enum ggml_opt_build_type build_type;

        // Multi-loss (ggmlR extension): several output heads, each with its own
        // labels, loss type and weight; the optimized total is
        //     loss = sum_i loss_w[i] * loss_i
        // Leave these NULL/0 for the single-head case — then `outputs` and
        // `loss_type` above are used and the built graph is identical, node for
        // node, to the one produced before multi-loss existed.
        // When n_loss > 0 the arrays take precedence and `outputs`/`loss_type`
        // are ignored; the arrays are copied by ggml_opt_init and need not
        // outlive the call. loss_w may be NULL, meaning all weights are 1.
        // All heads must share the same number of datapoints (batch size), and
        // must not mix GGML_OPT_LOSS_TYPE_SUM with the per-datapoint loss types.
        int64_t                        n_loss;      // number of heads, 0 = single-head (legacy) mode
        struct ggml_tensor    * const * outputs_multi; // [n_loss]
        const enum ggml_opt_loss_type * loss_type_multi; // [n_loss]
        const float                   * loss_w;      // [n_loss], NULL = all 1.0f

        // Width of the WEIGHTED_MEAN_SQUARED_ERROR weight tensor (ggmlR
        // extension). 0 or 1 keeps the per-datapoint behaviour ([1, nbatch],
        // broadcast over the outputs); a head's own ne[0] selects the
        // per-output mask ([ne_label, nbatch]). Any other value is rejected
        // when the graph is built. Ignored by every other loss type.
        int64_t loss_mask_ne0;

        int32_t opt_period; // after how many gradient accumulation steps an optimizer step should be done

        ggml_opt_get_optimizer_params get_opt_pars;    // callback for calculating optimizer parameters
        void *                        get_opt_pars_ud; // userdata for calculating optimizer parameters

        // only GGML_OPT_OPTIMIZER_TYPE_ADAMW needs m, v momenta per parameter tensor
        enum ggml_opt_optimizer_type optimizer;

        // Gradient clipping by global norm (ggmlR extension). Before the
        // optimizer step every gradient is divided by
        //     max(1, (norm + 1e-6) / max_grad_norm),  norm = L2 norm of all gradients,
        // i.e. scaled by min(1, max_grad_norm / (norm + 1e-6)), the formula
        // ag_capture_step() uses. 0 (the default) turns it off.
        float max_grad_norm;

        // ---- ggmlR extensions, appended (DIVERGENCE). ggml_opt_default_params()
        // zero-fills them; a struct built by hand instead would carry garbage
        // here, so always start from ggml_opt_default_params*().
        //
        // Per-head cross-entropy parameters, each an array of n_heads values
        // (n_heads = n_loss, or 1 in single-head mode) or NULL for the default.
        // They apply to CROSS_ENTROPY and SPARSE_CROSS_ENTROPY heads only and
        // must stay at their defaults for every other head.
        //   label_smoothing  eps in [0, 1)                       (default 0)
        //   focal_gamma      gamma >= 0, finite                  (default 0)
        //   focal_alpha      per-class weights: NULL or C finite values >= 0
        //   focal_alpha_n    length of each focal_alpha entry (must equal C)
        // alpha scales each class term; the loss is still divided by the
        // number of rows N, NOT by the summed weight of the true classes (the
        // Keras focal convention, unlike PyTorch's weighted mean reduction).
        // Routing (one place, see ce_route() in ggml-opt.cpp): a CROSS_ENTROPY
        // head with only eps > 0 keeps ggml_cross_entropy_loss() on smoothed
        // labels; gamma > 0, alpha, or SPARSE labels use
        // ggml_cross_entropy_loss_ext(). All defaults: graph unchanged.
        const float         * label_smoothing;
        const float         * focal_gamma;
        const float * const * focal_alpha;
        const int64_t       * focal_alpha_n;

        // CUSTOM heads: builder, its userdata, and the tensor budget of its
        // context per CUSTOM head (0 = 256). The graph size grows by
        // 8 * custom_max_nodes per CUSTOM head to leave room for the backward
        // pass and the optimizer step.
        ggml_opt_custom_loss_build_t custom_build;
        void                       * custom_build_ud;
        int64_t                      custom_max_nodes;
    };

    // get parameters for an optimization context with defaults set where possible
    // parameters for which no sensible defaults exist are supplied as arguments to this function
    GGML_API struct ggml_opt_params ggml_opt_default_params(
            ggml_backend_sched_t    backend_sched,
            enum ggml_opt_loss_type loss_type);

    // as ggml_opt_default_params, but for a model with several output heads
    // (ggmlR multi-loss extension). loss_w may be NULL, meaning all weights 1.
    // The caller still has to set ctx_compute/inputs and the outputs_multi
    // array in the returned params.
    GGML_API struct ggml_opt_params ggml_opt_default_params_multi(
            ggml_backend_sched_t            backend_sched,
            int64_t                         n_loss,
            const enum ggml_opt_loss_type * loss_type,
            const float                   * loss_w);

    GGML_API ggml_opt_context_t ggml_opt_init(struct ggml_opt_params params);

    // ggmlR (DIVERGENCE): ggml_opt_init() returns NULL instead of asserting
    // when the ggmlR loss extensions are invalid (bad label_smoothing /
    // focal_gamma / focal_alpha, a failing or misbehaving custom_build, ...),
    // after freeing everything it created. This returns the reason, for the
    // calling thread; "" if the last init on this thread did not fail that way.
    GGML_API const char * ggml_opt_init_last_error(void);
    GGML_API void ggml_opt_free(ggml_opt_context_t opt_ctx);

    // set gradients to zero, initialize loss, and optionally reset the optimizer
    GGML_API void ggml_opt_reset(ggml_opt_context_t opt_ctx, bool optimizer);

    GGML_API bool ggml_opt_static_graphs(ggml_opt_context_t opt_ctx); // whether the graphs are allocated_statically

    // forget which graph the scheduler holds, so the next ggml_opt_alloc() allocates again;
    // needed after the scheduler was used for another graph (e.g. a predict on the same model)
    GGML_API void ggml_opt_invalidate_alloc(ggml_opt_context_t opt_ctx);

    // ggmlR extension: tensor `name` in the graph last allocated by opt_ctx (with
    // static graphs that is a copy of the caller's graph); NULL if absent.
    GGML_API struct ggml_tensor * ggml_opt_graph_tensor(ggml_opt_context_t opt_ctx, const char * name);
    // ggmlR, DEBUG / NOT STABLE: number of nodes in the graph opt_ctx last
    // allocated (-1 if none). For tests pinning graph structure only; may
    // change or disappear without notice -- not part of the public contract.
    GGML_API int ggml_opt_graph_n_nodes(ggml_opt_context_t opt_ctx);

    // get underlying tensors that store data
    // if not using static graphs these pointers become invalid with the next call to ggml_opt_alloc
    GGML_API struct ggml_tensor * ggml_opt_inputs(  ggml_opt_context_t opt_ctx); // forward graph input tensor
    GGML_API struct ggml_tensor * ggml_opt_outputs( ggml_opt_context_t opt_ctx); // forward graph output tensor
    GGML_API struct ggml_tensor * ggml_opt_labels(  ggml_opt_context_t opt_ctx); // labels to compare outputs against
    GGML_API struct ggml_tensor * ggml_opt_loss_weights(ggml_opt_context_t opt_ctx); // per-datapoint weights (weighted MSE), NULL otherwise
    GGML_API struct ggml_tensor * ggml_opt_loss(    ggml_opt_context_t opt_ctx); // scalar tensor that contains the loss
    GGML_API struct ggml_tensor * ggml_opt_pred(    ggml_opt_context_t opt_ctx); // predictions made by outputs
    GGML_API struct ggml_tensor * ggml_opt_ncorrect(ggml_opt_context_t opt_ctx); // number of matching predictions between outputs and labels

    // Per-head variants of the accessors above (ggmlR multi-loss extension).
    // Head indices run [0, ggml_opt_n_loss); index 0 is what the accessors
    // above return, so single-head code needs no change.
    GGML_API int64_t              ggml_opt_n_loss(ggml_opt_context_t opt_ctx); // number of output heads, >= 1
    GGML_API struct ggml_tensor * ggml_opt_outputs_i     (ggml_opt_context_t opt_ctx, int64_t i);
    GGML_API struct ggml_tensor * ggml_opt_labels_i      (ggml_opt_context_t opt_ctx, int64_t i);
    GGML_API struct ggml_tensor * ggml_opt_loss_weights_i(ggml_opt_context_t opt_ctx, int64_t i);
    GGML_API struct ggml_tensor * ggml_opt_pred_i        (ggml_opt_context_t opt_ctx, int64_t i);
    GGML_API struct ggml_tensor * ggml_opt_ncorrect_i    (ggml_opt_context_t opt_ctx, int64_t i);
    // Per-head loss scalar, BEFORE weighting and reduction — for reporting the
    // individual heads in the training history. ggml_opt_loss() returns the
    // weighted total that is actually optimized.
    GGML_API struct ggml_tensor * ggml_opt_loss_i        (ggml_opt_context_t opt_ctx, int64_t i);

    // Tell the context where each head's labels sit inside a dataset label row
    // (in elements). Needed when driving ggml_opt_epoch directly instead of
    // going through ggml_opt_fit_multi, which sets them itself. n_loss must
    // match the context's head count.
    GGML_API void ggml_opt_set_labels_offs(
            ggml_opt_context_t opt_ctx,
            int64_t            n_loss,
            const int64_t    * labels_offs);

    // get the gradient accumulator for a node from the forward graph
    GGML_API struct ggml_tensor * ggml_opt_grad_acc(ggml_opt_context_t opt_ctx, struct ggml_tensor * node);

    // ggmlR extension (DIVERGENCE): optimizer state for checkpoint/resume.
    // ready = static graphs, optimizer graph built, AdamW momenta allocated.
    // ggml_opt_momenta() returns false (all outputs NULL) for a slot that is
    // not a parameter; slots run 0 .. ggml_opt_n_momenta() - 1.
    GGML_API bool    ggml_opt_state_ready(ggml_opt_context_t opt_ctx);
    GGML_API int64_t ggml_opt_get_iter   (ggml_opt_context_t opt_ctx);
    GGML_API bool    ggml_opt_set_iter   (ggml_opt_context_t opt_ctx, int64_t iter); // false if not ready or iter < 1
    GGML_API int32_t ggml_opt_get_opt_i  (ggml_opt_context_t opt_ctx);               // position inside the accumulation period
    GGML_API int64_t ggml_opt_n_momenta  (ggml_opt_context_t opt_ctx);
    GGML_API bool    ggml_opt_momenta    (ggml_opt_context_t opt_ctx, int64_t i,
            struct ggml_tensor ** param, struct ggml_tensor ** m, struct ggml_tensor ** v);

    GGML_API enum ggml_opt_optimizer_type ggml_opt_context_optimizer_type(ggml_opt_context_t); //TODO consistent naming scheme

    GGML_API const char * ggml_opt_optimizer_name(enum ggml_opt_optimizer_type);

    // ====== Optimization Result ======

    GGML_API ggml_opt_result_t ggml_opt_result_init(void);
    GGML_API void ggml_opt_result_free(ggml_opt_result_t result);
    GGML_API void ggml_opt_result_reset(ggml_opt_result_t result);

    // get data from result, uncertainties are optional and can be ignored by passing NULL
    GGML_API void ggml_opt_result_ndata(   ggml_opt_result_t result, int64_t * ndata);                  // writes 1 value, number of datapoints
    GGML_API void ggml_opt_result_loss(    ggml_opt_result_t result, double  * loss,     double * unc); // writes 1 value
    GGML_API void ggml_opt_result_pred(    ggml_opt_result_t result, int32_t * pred);                   // writes ndata values
    GGML_API void ggml_opt_result_accuracy(ggml_opt_result_t result, double  * accuracy, double * unc); // writes 1 value

    // Per-head results (ggmlR multi-loss extension). The accessors above report
    // head 0, so single-output callers need no change. Accuracy is NAN for a
    // head whose loss is not cross-entropy.
    GGML_API int64_t ggml_opt_result_n_loss(ggml_opt_result_t result);
    GGML_API void ggml_opt_result_loss_i(    ggml_opt_result_t result, int64_t i, double * loss,     double * unc);
    GGML_API void ggml_opt_result_accuracy_i(ggml_opt_result_t result, int64_t i, double * accuracy, double * unc);

    // ====== Computation ======

    // if not using static graphs, this function must be called prior to ggml_opt_alloc
    GGML_API void ggml_opt_prepare_alloc(
        ggml_opt_context_t    opt_ctx,
        struct ggml_context * ctx_compute,
        struct ggml_cgraph  * gf,
        struct ggml_tensor  * inputs,
        struct ggml_tensor  * outputs);

    // as ggml_opt_prepare_alloc, for a model with several output heads
    // (ggmlR multi-loss extension). n_loss must match the one the context was
    // initialized with.
    GGML_API void ggml_opt_prepare_alloc_multi(
        ggml_opt_context_t             opt_ctx,
        struct ggml_context          * ctx_compute,
        struct ggml_cgraph           * gf,
        struct ggml_tensor           * inputs,
        int64_t                        n_loss,
        struct ggml_tensor   * const * outputs);

    // allocate the next graph for evaluation, either forward or forward + backward
    // must be called exactly once prior to calling ggml_opt_eval
    GGML_API void ggml_opt_alloc(ggml_opt_context_t opt_ctx, bool backward);

    // do forward pass, increment result if not NULL, do backward pass if allocated
    GGML_API void ggml_opt_eval(ggml_opt_context_t opt_ctx, ggml_opt_result_t result);

    // ############################################################################
    // ## The high-level functions start here. They do not depend on any private ##
    // ## functions or structs and can be copied to and adapted for user code.   ##
    // ############################################################################

    // ====== Intended Usage ======
    //
    // 1. Select the appropriate loss for your problem.
    // 2. Create a dataset and set the data for the "data" tensor. Also set the "labels" tensor if your loss needs them.
    //    Setting the shard size to 1 will be fine, it's the granularity with which data is shuffled/loaded (bigger values are faster).
    // 3. Create a GGML graph for your model with no_alloc == true. Use two separate contexts for the tensors.
    //    The first context should contain the model parameters and inputs and be allocated statically in user code.
    //    The second context should contain all other tensors and will be (re)allocated automatically.
    //    Due to this automated allocation the data of the second context is not defined when accessed in user code.
    //    Note that the second dimension of the inputs/outputs are interpreted as the number of datapoints in those tensors.
    // 4. Call ggml_opt_fit. If you need more control you can use ggml_opt_epoch instead.

    // signature for a callback while evaluating opt_ctx on dataset, called after an evaluation
    typedef void (*ggml_opt_epoch_callback)(
            bool               train,       // true after training evaluation, false after validation evaluation
            ggml_opt_context_t opt_ctx,
            ggml_opt_dataset_t dataset,
            ggml_opt_result_t  result,      // result associated with the dataset subsection
            int64_t            ibatch,      // number of batches that have been evaluated so far
            int64_t            ibatch_max,  // total number of batches in this dataset subsection
            int64_t            t_start_us); // time at which the evaluation on the dataset subsection was started

    // do training on front of dataset, do evaluation only on back of dataset
    GGML_API void ggml_opt_epoch(
            ggml_opt_context_t      opt_ctx,
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,   // result to increment during training, ignored if NULL
            ggml_opt_result_t       result_eval,    // result to increment during evaluation, ignored if NULL
            int64_t                 idata_split,    // data index at which to split training and evaluation
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    // callback that prints a progress bar on stderr
    GGML_API void ggml_opt_epoch_callback_progress_bar(
            bool               train,
            ggml_opt_context_t opt_ctx,
            ggml_opt_dataset_t dataset,
            ggml_opt_result_t  result,
            int64_t            ibatch,
            int64_t            ibatch_max,
            int64_t            t_start_us);

    // fit model defined by inputs and outputs to dataset
    GGML_API void ggml_opt_fit(
            ggml_backend_sched_t            backend_sched,  // backend scheduler for constructing the compute graphs
            struct ggml_context           * ctx_compute,    // context with temporarily allocated tensors to calculate the outputs
            struct ggml_tensor            * inputs,         // input tensor with shape [ne_datapoint, ndata_batch]
            struct ggml_tensor            * outputs,        // output tensor, must have shape [ne_label, ndata_batch] if labels are used
            ggml_opt_dataset_t              dataset,        // dataset with data and optionally also labels
            enum ggml_opt_loss_type         loss_type,      // loss to minimize
            enum ggml_opt_optimizer_type    optimizer,      // sgd or adamw
            ggml_opt_get_optimizer_params   get_opt_pars,   // callback to get optimizer params, userdata is pointer to epoch (of type int64_t)
            int64_t                         nepoch,         // how many times the dataset should be iterated over
            int64_t                         nbatch_logical, // datapoints optimizer step, must be a multiple of ndata_batch in inputs/outputs
            float                           val_split,      // fraction of the dataset to use for validation, must be in [0.0f, 1.0f)
            bool                            silent);        // whether or not info prints to stderr should be suppressed

    // as ggml_opt_fit, for a model with several output heads (ggmlR multi-loss
    // extension). The dataset holds the labels of all heads concatenated along
    // ne[0]; labels_offs[i]/labels_ne[i] give the offset and width of head i
    // within a label row. All heads share the dataset's datapoints.
    GGML_API void ggml_opt_fit_multi(
            ggml_backend_sched_t            backend_sched,
            struct ggml_context           * ctx_compute,
            struct ggml_tensor            * inputs,
            int64_t                         n_loss,         // number of output heads
            struct ggml_tensor    * const * outputs,        // [n_loss]
            const enum ggml_opt_loss_type * loss_type,      // [n_loss]
            const float                   * loss_w,         // [n_loss], NULL = all 1.0f
            const int64_t                 * labels_offs,    // [n_loss], offset of head i in a label row
            ggml_opt_dataset_t              dataset,
            enum ggml_opt_optimizer_type    optimizer,
            ggml_opt_get_optimizer_params   get_opt_pars,
            int64_t                         nepoch,
            int64_t                         nbatch_logical,
            float                           val_split,
            bool                            silent);


#ifdef  __cplusplus
}
#endif
