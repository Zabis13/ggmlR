# Optimization functions for training and fine-tuning
# Wraps ggml-opt API

# ============================================================================
# Loss Type Constants
# ============================================================================

#' Loss and optimizer type constants
#'
#' Integer constants selecting the loss function and the optimizer for
#' \code{\link{ggml_opt_init}}, \code{\link{ggml_opt_fit}} and related
#' training functions.
#'
#' Loss types:
#' \describe{
#'   \item{\code{ggml_opt_loss_type_mean()}}{Custom loss: reduces outputs to
#'     their mean value.}
#'   \item{\code{ggml_opt_loss_type_sum()}}{Custom loss: reduces outputs to
#'     their sum.}
#'   \item{\code{ggml_opt_loss_type_cross_entropy()}}{Cross entropy, for
#'     classification. Softmaxes its input across the class axis, so it
#'     expects logits.}
#'   \item{\code{ggml_opt_loss_type_mse()}}{Mean squared error, for
#'     regression.}
#'   \item{\code{ggml_opt_loss_type_weighted_mse()}}{Per-datapoint weighted
#'     MSE: \code{sum(w * (pred - y)^2) / nelements}, where \code{w} is a
#'     per-sample weight supplied via \code{\link{ggml_opt_dataset_weights}}.}
#'   \item{\code{ggml_opt_loss_type_mae()}}{Mean absolute error (L1),
#'     \code{mean(|pred - y|)}. Its gradient is \code{sgn(pred - y)}, so a
#'     far-off datapoint pulls no harder than a near one -- which is what
#'     makes it more robust to outliers than MSE, at the cost of a gradient
#'     that does not vanish as the fit improves.}
#'   \item{\code{ggml_opt_loss_type_huber()}}{Huber (smooth L1) loss with
#'     \code{delta = 1} (fixed, the usual default): \code{0.5 * e^2} where
#'     \code{|e| <= 1} and \code{|e| - 0.5} beyond it. Quadratic near zero,
#'     so unlike MAE the gradient vanishes at the optimum, and linear far out,
#'     so unlike MSE a single outlier cannot dominate the batch.}
#'   \item{\code{ggml_opt_loss_type_binary_cross_entropy()}}{Element-wise
#'     binary cross-entropy, \code{mean(-[y*log(p) + (1-y)*log(1-p)])}.
#'     Unlike cross entropy, it treats every output as an independent
#'     Bernoulli and expects \emph{probabilities} -- so the model's last layer
#'     should end in a sigmoid. It is the loss for multi-label targets and for
#'     a single-unit binary output. Inputs are clamped away from 0 and 1
#'     internally, since \code{log(0)} would otherwise poison the whole
#'     batch.}
#'   \item{\code{ggml_opt_loss_type_sparse_cross_entropy()}}{Cross entropy
#'     with class-index labels: one 0-based index per output row instead of a
#'     one-hot row. Internally the dataset holds the index as an F32 value
#'     (one label element per row), which the graph casts to an integer once;
#'     indices must be whole numbers in \code{[0, C)}, \code{C <= 2^24}.
#'     Supports the same \code{label_smoothing} / \code{focal_gamma} /
#'     \code{focal_alpha} options as cross entropy.}
#'   \item{\code{ggml_opt_loss_type_custom()}}{A loss built by a user
#'     function from ggml ops; see the \code{loss_ext} argument of
#'     \code{\link{ggml_opt_init_for_fit}}.}
#' }
#'
#' Optimizer types:
#' \describe{
#'   \item{\code{ggml_opt_optimizer_type_adamw()}}{AdamW: Adam with weight
#'     decay, recommended for most tasks.}
#'   \item{\code{ggml_opt_optimizer_type_sgd()}}{Stochastic gradient descent:
#'     simpler but may require tuning.}
#' }
#'
#' @return Integer constant.
#' @seealso \link{ggmlR-optimization} for the full list of training functions.
#' @name ggml_opt_loss_type
NULL

#' @rdname ggml_opt_loss_type
#' @export
ggml_opt_loss_type_mean <- function() {
  .Call("R_ggml_opt_loss_type_mean")
}

#' @rdname ggml_opt_loss_type
#' @export
ggml_opt_loss_type_sum <- function() {
  .Call("R_ggml_opt_loss_type_sum")
}

#' @rdname ggml_opt_loss_type
#' @export
ggml_opt_loss_type_cross_entropy <- function() {
  .Call("R_ggml_opt_loss_type_cross_entropy")
}

#' @rdname ggml_opt_loss_type
#' @export
ggml_opt_loss_type_mse <- function() {
  .Call("R_ggml_opt_loss_type_mse")
}

#' @rdname ggml_opt_loss_type
#' @export
ggml_opt_loss_type_weighted_mse <- function() {
  .Call("R_ggml_opt_loss_type_weighted_mse")
}

#' @rdname ggml_opt_loss_type
#' @export
ggml_opt_loss_type_mae <- function() {
  .Call("R_ggml_opt_loss_type_mae")
}

#' @rdname ggml_opt_loss_type
#' @export
ggml_opt_loss_type_huber <- function() {
  .Call("R_ggml_opt_loss_type_huber")
}

#' @rdname ggml_opt_loss_type
#' @export
ggml_opt_loss_type_binary_cross_entropy <- function() {
  .Call("R_ggml_opt_loss_type_binary_cross_entropy")
}

#' @rdname ggml_opt_loss_type
#' @export
ggml_opt_loss_type_sparse_cross_entropy <- function() {
  .Call("R_ggml_opt_loss_type_sparse_cross_entropy")
}

#' @rdname ggml_opt_loss_type
#' @export
ggml_opt_loss_type_custom <- function() {
  .Call("R_ggml_opt_loss_type_custom")
}

# ============================================================================
# Optimizer Type Constants
# ============================================================================

#' @rdname ggml_opt_loss_type
#' @export
ggml_opt_optimizer_type_adamw <- function() {
  .Call("R_ggml_opt_optimizer_type_adamw")
}

#' @rdname ggml_opt_loss_type
#' @export
ggml_opt_optimizer_type_sgd <- function() {
  .Call("R_ggml_opt_optimizer_type_sgd")
}

# ============================================================================
# Dataset Functions
# ============================================================================

#' Optimization datasets
#'
#' Create, inspect and batch a dataset for \code{ggml-opt} training.
#'
#' \describe{
#'   \item{\code{ggml_opt_dataset_init()}}{Creates a dataset with the given
#'     data and label types.}
#'   \item{\code{ggml_opt_dataset_free()}}{Releases memory associated with a
#'     dataset.}
#'   \item{\code{ggml_opt_dataset_ndata()}}{Number of datapoints.}
#'   \item{\code{ggml_opt_dataset_data()}}{The underlying data tensor, shape
#'     \code{[ne_datapoint, ndata]}.}
#'   \item{\code{ggml_opt_dataset_labels()}}{The underlying labels tensor,
#'     shape \code{[ne_label, ndata]}, or NULL if no labels.}
#'   \item{\code{ggml_opt_dataset_weights()}}{The loss weights tensor; see
#'     section \emph{Loss weights}.}
#'   \item{\code{ggml_opt_dataset_shuffle()}}{Shuffles the dataset using the
#'     RNG of the optimizer context. That RNG is seeded from R's RNG at the
#'     first shuffle on the context (one number is drawn), so
#'     \code{set.seed()} reproduces and varies the order; later shuffles on
#'     the same context continue its stream without drawing again. A context
#'     that never shuffles consumes nothing from R's RNG.}
#'   \item{\code{ggml_opt_dataset_get_batch()}}{Copies a batch of data and
#'     labels to the provided tensors.}
#'   \item{\code{ggml_opt_dataset_get_batch_head()}}{Multi-output counterpart
#'     of \code{ggml_opt_dataset_get_batch()}. The dataset's labels hold every
#'     head's labels concatenated along the first dimension; this copies just
#'     the slice belonging to one head.}
#' }
#'
#' @section Loss weights:
#' \code{ggml_opt_dataset_weights()} returns the (lazily allocated) loss
#' weights tensor with shape \code{[ne0, ndata]}. The first call allocates it;
#' fill it via \code{ggml_backend_tensor_set_data()}. Used together with
#' \code{ggml_opt_loss_type_weighted_mse()} (see \link{ggml_opt_loss_type}).
#'
#' \code{ne0 = 1} gives one weight per datapoint, broadcast over the outputs --
#' the original behaviour. \code{ne0 = ne_label} gives a per-output-element
#' mask, which is what a Q-model needs: weight 1 on the action that has a
#' TD target, 0 elsewhere, so only that coordinate is trained.
#'
#' The mask does not change the denominator: the loss stays
#' \code{sum(w * (pred - y)^2) / nelements(pred)}, so zeroed elements drop out
#' of the numerator without renormalising over the active coordinates.
#'
#' Calling this again with a different \code{ne0} than the allocation is an
#' error rather than a silent return of the cached tensor -- both shapes
#' broadcast, so a mismatch would otherwise weight the wrong thing unnoticed.
#'
#' @param type_data GGML type for data tensor (e.g., GGML_TYPE_F32)
#' @param type_label GGML type for label tensor (e.g., GGML_TYPE_F32)
#' @param ne_datapoint Number of elements per datapoint
#' @param ne_label Number of elements per label (0 if no labels)
#' @param ndata Total number of datapoints
#' @param ndata_shard Shard size for shuffling (1 is fine for most cases)
#' @param dataset External pointer to dataset
#' @param ne0 Width of the weight tensor: 1 for per-datapoint weights, or the
#'   label width for a per-output mask.
#' @param opt_ctx External pointer to optimizer context
#' @param idata Number of datapoints to shuffle (-1 for all)
#' @param data_batch Tensor to receive data batch. For
#'   \code{ggml_opt_dataset_get_batch_head()} may be NULL to copy only the
#'   labels (the caller copies the inputs once, with the first head).
#' @param labels_batch Tensor to receive labels batch (can be NULL for
#'   \code{ggml_opt_dataset_get_batch()}); for
#'   \code{ggml_opt_dataset_get_batch_head()}, this head's labels batch tensor.
#' @param ibatch Batch index, 0-based
#' @return \code{ggml_opt_dataset_init()}: external pointer to dataset.
#'   \code{ggml_opt_dataset_ndata()}: number of datapoints.
#'   \code{ggml_opt_dataset_data()}, \code{ggml_opt_dataset_labels()},
#'   \code{ggml_opt_dataset_weights()}: external pointer to the tensor (labels
#'   may be NULL). \code{ggml_opt_dataset_free()},
#'   \code{ggml_opt_dataset_shuffle()}, \code{ggml_opt_dataset_get_batch()},
#'   \code{ggml_opt_dataset_get_batch_head()}: NULL invisibly.
#' @seealso \link{ggmlR-optimization} for the full list of training functions.
#' @name ggml_opt_dataset
NULL

#' @rdname ggml_opt_dataset
#' @export
ggml_opt_dataset_init <- function(type_data, type_label, ne_datapoint, ne_label, ndata, ndata_shard = 1) {
  .Call("R_ggml_opt_dataset_init",
        as.integer(type_data),
        as.integer(type_label),
        as.numeric(ne_datapoint),
        as.numeric(ne_label),
        as.numeric(ndata),
        as.numeric(ndata_shard))
}

#' @rdname ggml_opt_dataset
#' @export
ggml_opt_dataset_free <- function(dataset) {
  invisible(.Call("R_ggml_opt_dataset_free", dataset))
}

#' @rdname ggml_opt_dataset
#' @export
ggml_opt_dataset_ndata <- function(dataset) {
  .Call("R_ggml_opt_dataset_ndata", dataset)
}

#' @rdname ggml_opt_dataset
#' @export
ggml_opt_dataset_data <- function(dataset) {
  .Call("R_ggml_opt_dataset_data", dataset)
}

#' @rdname ggml_opt_dataset
#' @export
ggml_opt_dataset_labels <- function(dataset) {
  .Call("R_ggml_opt_dataset_labels", dataset)
}

#' @rdname ggml_opt_dataset
#' @export
ggml_opt_dataset_weights <- function(dataset, ne0 = 1L) {
  .Call("R_ggml_opt_dataset_weights", dataset, as.numeric(ne0))
}

#' @rdname ggml_opt_dataset
#' @export
ggml_opt_dataset_shuffle <- function(opt_ctx, dataset, idata = -1) {
  invisible(.Call("R_ggml_opt_dataset_shuffle", opt_ctx, dataset, as.numeric(idata)))
}

#' @rdname ggml_opt_dataset
#' @export
ggml_opt_dataset_get_batch <- function(dataset, data_batch, labels_batch = NULL, ibatch) {
  invisible(.Call("R_ggml_opt_dataset_get_batch", dataset, data_batch, labels_batch, as.numeric(ibatch)))
}

# ============================================================================
# Optimizer Context Functions
# ============================================================================

#' Get default optimizer parameters
#'
#' Returns a list with default optimization parameters.
#'
#' @param sched Backend scheduler
#' @param loss_type Loss type constant
#' @return List with loss_type, build_type, opt_period, optimizer
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_default_params <- function(sched, loss_type) {
  .Call("R_ggml_opt_default_params", sched, as.integer(loss_type))
}

#' Initialize optimizer context
#'
#' Creates a new optimizer context for training.
#'
#' @param sched Backend scheduler
#' @param loss_type Loss type (use ggml_opt_loss_type_* functions)
#' @param optimizer Optimizer type (use ggml_opt_optimizer_type_* functions)
#' @param opt_period Gradient accumulation steps before optimizer step
#' @param ctx_compute Compute context for static graph mode (or NULL)
#' @param inputs Input tensor for static graph mode (or NULL)
#' @param outputs Output tensor for static graph mode (or NULL)
#' @return External pointer to optimizer context
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_init <- function(sched, loss_type, optimizer = ggml_opt_optimizer_type_adamw(), opt_period = 1L,
                          ctx_compute = NULL, inputs = NULL, outputs = NULL) {
  .Call("R_ggml_opt_init", sched, as.integer(loss_type), as.integer(optimizer), as.integer(opt_period),
        ctx_compute, inputs, outputs)
}

#' Free optimizer context
#'
#' Releases memory associated with an optimizer context.
#'
#' @param opt_ctx External pointer to optimizer context
#' @return NULL invisibly
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_free <- function(opt_ctx) {
  invisible(.Call("R_ggml_opt_free", opt_ctx))
}

#' Reset optimizer context
#'
#' Resets gradients to zero, initializes loss, and optionally resets optimizer state.
#'
#' The shuffle RNG is not reset: once seeded (at the first
#' \code{\link{ggml_opt_dataset_shuffle}} on the context) it continues its
#' stream. A reused context therefore shuffles differently from a fresh one
#' created under the same \code{set.seed()}; create a new context for an
#' exactly repeated order.
#'
#' @param opt_ctx External pointer to optimizer context
#' @param optimizer Whether to also reset optimizer state (momentum, etc.)
#' @return NULL invisibly
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_reset <- function(opt_ctx, optimizer = FALSE) {
  invisible(.Call("R_ggml_opt_reset", opt_ctx, as.logical(optimizer)))
}

#' Check if using static graphs
#'
#' @param opt_ctx External pointer to optimizer context
#' @return Logical indicating if graphs are statically allocated
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_static_graphs <- function(opt_ctx) {
  .Call("R_ggml_opt_static_graphs", opt_ctx)
}

#' Get inputs tensor from optimizer context
#'
#' @param opt_ctx External pointer to optimizer context
#' @return External pointer to inputs tensor
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_inputs <- function(opt_ctx) {
  .Call("R_ggml_opt_inputs", opt_ctx)
}

#' Get outputs tensor from optimizer context
#'
#' @param opt_ctx External pointer to optimizer context
#' @return External pointer to outputs tensor
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_outputs <- function(opt_ctx) {
  .Call("R_ggml_opt_outputs", opt_ctx)
}

#' Get labels tensor from optimizer context
#'
#' @param opt_ctx External pointer to optimizer context
#' @return External pointer to labels tensor
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_labels <- function(opt_ctx) {
  .Call("R_ggml_opt_labels", opt_ctx)
}

#' Get loss tensor from optimizer context
#'
#' @param opt_ctx External pointer to optimizer context
#' @return External pointer to loss tensor
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_loss <- function(opt_ctx) {
  .Call("R_ggml_opt_loss", opt_ctx)
}

#' Get predictions tensor from optimizer context
#'
#' @param opt_ctx External pointer to optimizer context
#' @return External pointer to predictions tensor
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_pred <- function(opt_ctx) {
  .Call("R_ggml_opt_pred", opt_ctx)
}

#' Get number of correct predictions tensor
#'
#' @param opt_ctx External pointer to optimizer context
#' @return External pointer to ncorrect tensor
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_ncorrect <- function(opt_ctx) {
  .Call("R_ggml_opt_ncorrect", opt_ctx)
}

#' Number of output heads in an optimizer context
#'
#' @param opt_ctx External pointer to optimizer context
#' @return Integer number of output heads (1 for single-output models)
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_n_loss <- function(opt_ctx) {
  .Call("R_ggml_opt_n_loss", opt_ctx)
}

#' Get one output head's tensors from an optimizer context
#'
#' Per-head counterparts of \code{ggml_opt_outputs()} and friends, for
#' multi-output models. \code{ihead} is 1-based; head 1 is what the
#' single-head accessors return.
#'
#' @param opt_ctx External pointer to optimizer context
#' @param ihead Output head index, 1-based
#' @return External pointer to the tensor, or NULL if this head has none
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_outputs_i <- function(opt_ctx, ihead) {
  .Call("R_ggml_opt_outputs_i", opt_ctx, as.integer(ihead))
}

#' @rdname ggml_opt_outputs_i
#' @export
ggml_opt_labels_i <- function(opt_ctx, ihead) {
  .Call("R_ggml_opt_labels_i", opt_ctx, as.integer(ihead))
}

#' @rdname ggml_opt_outputs_i
#' @export
ggml_opt_loss_weights_i <- function(opt_ctx, ihead) {
  .Call("R_ggml_opt_loss_weights_i", opt_ctx, as.integer(ihead))
}

#' @rdname ggml_opt_outputs_i
#' @export
ggml_opt_pred_i <- function(opt_ctx, ihead) {
  .Call("R_ggml_opt_pred_i", opt_ctx, as.integer(ihead))
}

#' @rdname ggml_opt_outputs_i
#' @export
ggml_opt_ncorrect_i <- function(opt_ctx, ihead) {
  .Call("R_ggml_opt_ncorrect_i", opt_ctx, as.integer(ihead))
}

#' Get one head's loss scalar, before weighting
#'
#' Returns the head's own loss, before it is multiplied by its
#' \code{loss_weights} entry and summed into the total. \code{ggml_opt_loss()}
#' returns the weighted total that is actually optimized.
#'
#' @param opt_ctx External pointer to optimizer context
#' @param ihead Output head index, 1-based
#' @return External pointer to the head's loss tensor
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_loss_i <- function(opt_ctx, ihead) {
  .Call("R_ggml_opt_loss_i", opt_ctx, as.integer(ihead))
}

#' Get optimizer type from context
#'
#' @param opt_ctx External pointer to optimizer context
#' @return Integer optimizer type constant
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_context_optimizer_type <- function(opt_ctx) {
  .Call("R_ggml_opt_context_optimizer_type", opt_ctx)
}

#' Get optimizer name
#'
#' @param optimizer_type Integer optimizer type constant
#' @return Character string with optimizer name
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_optimizer_name <- function(optimizer_type) {
  .Call("R_ggml_opt_optimizer_name", as.integer(optimizer_type))
}

# ============================================================================
# Result Functions
# ============================================================================

#' Optimization results
#'
#' A result object accumulates training statistics (loss, accuracy,
#' predictions) over an epoch.
#'
#' \describe{
#'   \item{\code{ggml_opt_result_init()}}{Creates a new result object.}
#'   \item{\code{ggml_opt_result_free()}, \code{ggml_opt_result_reset()}}{Free
#'     or reset a result.}
#'   \item{\code{ggml_opt_result_ndata()}}{Number of datapoints processed.}
#'   \item{\code{ggml_opt_result_loss()}, \code{ggml_opt_result_accuracy()}}{
#'     The weighted total the optimizer minimizes, and its accuracy.}
#'   \item{\code{ggml_opt_result_pred()}}{Predictions as an integer vector;
#'     its length equals the number of datapoints processed.}
#'   \item{\code{ggml_opt_result_n_loss()}}{Number of output heads
#'     accumulated. Zero before the first epoch has run, so callers must
#'     treat a freshly reset result as holding no per-head data yet.}
#'   \item{\code{ggml_opt_result_loss_i()}, \code{ggml_opt_result_accuracy_i()}}{
#'     Per-head counterparts of \code{ggml_opt_result_loss()} and
#'     \code{ggml_opt_result_accuracy()}: they report a single head on its
#'     own, before weighting, for the training history. Heads whose loss is
#'     not cross-entropy have no accuracy; those return \code{NA}.}
#' }
#'
#' @param result External pointer to result object
#' @param ihead Output head index, 1-based
#' @return \code{ggml_opt_result_init()}: external pointer to result object.
#'   \code{ggml_opt_result_free()}, \code{ggml_opt_result_reset()}: NULL
#'   invisibly. \code{ggml_opt_result_ndata()}: number of datapoints.
#'   \code{ggml_opt_result_loss()}, \code{ggml_opt_result_accuracy()},
#'   \code{ggml_opt_result_loss_i()}, \code{ggml_opt_result_accuracy_i()}:
#'   named numeric vector with the value and its 'uncertainty'.
#'   \code{ggml_opt_result_n_loss()}: integer number of heads.
#'   \code{ggml_opt_result_pred()}: integer vector of predictions.
#' @seealso \link{ggmlR-optimization} for the full list of training functions.
#' @name ggml_opt_result
NULL

#' @rdname ggml_opt_result
#' @export
ggml_opt_result_init <- function() {
  .Call("R_ggml_opt_result_init")
}

#' @rdname ggml_opt_result
#' @export
ggml_opt_result_free <- function(result) {
  invisible(.Call("R_ggml_opt_result_free", result))
}

#' @rdname ggml_opt_result
#' @export
ggml_opt_result_reset <- function(result) {
  invisible(.Call("R_ggml_opt_result_reset", result))
}

#' @rdname ggml_opt_result
#' @export
ggml_opt_result_ndata <- function(result) {
  .Call("R_ggml_opt_result_ndata", result)
}

#' @rdname ggml_opt_result
#' @export
ggml_opt_result_loss <- function(result) {
  .Call("R_ggml_opt_result_loss", result)
}

#' @rdname ggml_opt_result
#' @export
ggml_opt_result_accuracy <- function(result) {
  .Call("R_ggml_opt_result_accuracy", result)
}

#' @rdname ggml_opt_result
#' @export
ggml_opt_result_n_loss <- function(result) {
  .Call("R_ggml_opt_result_n_loss", result)
}

#' @rdname ggml_opt_result
#' @export
ggml_opt_result_loss_i <- function(result, ihead) {
  .Call("R_ggml_opt_result_loss_i", result, as.integer(ihead))
}

#' @rdname ggml_opt_result
#' @export
ggml_opt_result_accuracy_i <- function(result, ihead) {
  .Call("R_ggml_opt_result_accuracy_i", result, as.integer(ihead))
}

# ============================================================================
# Computation Functions
# ============================================================================

#' Allocate graph for evaluation
#'
#' Must be called before ggml_opt_eval. Allocates forward or forward+backward graph.
#'
#' @param opt_ctx External pointer to optimizer context
#' @param backward Whether to allocate backward graph (for training)
#' @return NULL invisibly
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_alloc <- function(opt_ctx, backward = TRUE) {
  invisible(.Call("R_ggml_opt_alloc", opt_ctx, as.logical(backward)))
}

#' Evaluate model
#'
#' Performs forward pass, optionally increments result, and does backward pass if allocated.
#'
#' @param opt_ctx External pointer to optimizer context
#' @param result External pointer to result object (optional)
#' @return NULL invisibly
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_eval <- function(opt_ctx, result = NULL) {
  invisible(.Call("R_ggml_opt_eval", opt_ctx, result))
}

# ============================================================================
# High-Level Training Function
# ============================================================================

#' Fit model to dataset
#'
#' High-level function to train a model on a dataset.
#' This is the recommended way to train models.
#'
#' @param sched Backend scheduler
#' @param ctx_compute Compute context (for temporary tensors)
#' @param inputs Input tensor with shape [ne_datapoint, batch_size]
#' @param outputs Output tensor with shape [ne_label, batch_size]
#' @param dataset Dataset created with ggml_opt_dataset_init
#' @param loss_type Loss type (default: MSE)
#' @param optimizer Optimizer type (default: AdamW)
#' @param nepoch Number of epochs
#' @param nbatch_logical Logical batch size (for gradient accumulation)
#' @param val_split Fraction of data for validation (0.0 to 1.0)
#' @param silent Whether to suppress progress output
#' @return NULL invisibly
#' @export
#' @seealso \link{ggmlR-optimization}
#' @examples
#' # Full training requires building a computation graph
#' # See package vignettes for complete examples
#' if (FALSE) {
#' cpu <- ggml_backend_cpu_init()
#' sched <- ggml_backend_sched_new(list(cpu))
#' dataset <- ggml_opt_dataset_init(GGML_TYPE_F32, GGML_TYPE_F32, 10, 1, 1000)
#' # ... build model graph with ctx_compute, inputs, outputs ...
#' ggml_opt_fit(sched, ctx_compute, inputs, outputs, dataset,
#'              nepoch = 10, val_split = 0.1)
#' ggml_opt_dataset_free(dataset)
#' ggml_backend_sched_free(sched)
#' ggml_backend_free(cpu)
#' }
ggml_opt_fit <- function(sched, ctx_compute, inputs, outputs, dataset,
                         loss_type = ggml_opt_loss_type_mse(),
                         optimizer = ggml_opt_optimizer_type_adamw(),
                         nepoch = 1, nbatch_logical = 32,
                         val_split = 0.0, silent = FALSE) {
  invisible(.Call("R_ggml_opt_fit",
                  sched, ctx_compute, inputs, outputs, dataset,
                  as.integer(loss_type), as.integer(optimizer),
                  as.numeric(nepoch), as.numeric(nbatch_logical),
                  as.numeric(val_split), as.logical(silent)))
}

#' Fit a multi-output model
#'
#' Trains a model with several output heads. Each head has its own labels,
#' loss type and weight; the optimized total is
#' \code{sum(loss_weights[i] * loss_i)}.
#'
#' All heads share the dataset's datapoints. The dataset's labels hold every
#' head's labels concatenated along the first dimension: head \code{i} occupies
#' \code{labels_offs[i] + seq_len(width_i)} of each label row.
#'
#' @param sched Backend scheduler
#' @param ctx_compute Compute context holding the model graph
#' @param inputs Input tensor
#' @param outputs List of output tensors, one per head
#' @param dataset Dataset with data and concatenated labels
#' @param loss_types Integer vector of loss type constants, one per head
#' @param loss_weights Numeric vector of head weights (default: all 1)
#' @param labels_offs Numeric vector of label offsets, 0-based, one per head
#' @param optimizer Optimizer type constant
#' @param nepoch Number of epochs
#' @param nbatch_logical Logical batch size
#' @param val_split Fraction of the data used for validation
#' @param silent Suppress progress output
#' @return Named list with train_loss, val_loss (plus train_accuracy and
#'   val_accuracy for a single head only -- several heads have no aggregate
#'   accuracy),
#'   head_loss (a nepoch x nhead matrix of unweighted per-head losses) and
#'   head_accuracy (same shape; NA for heads whose loss is not cross-entropy)
#' @seealso \code{\link{ggml_fit_opt_multi}}, which this wraps and which adds
#'   callbacks and shuffling control
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_fit_multi <- function(sched, ctx_compute, inputs, outputs, dataset,
                               loss_types,
                               loss_weights = rep(1, length(outputs)),
                               labels_offs = NULL,
                               optimizer = ggml_opt_optimizer_type_adamw(),
                               nepoch = 1, nbatch_logical = 32,
                               val_split = 0.0, silent = FALSE) {
  # Thin wrapper: ggml_fit_opt_multi() is the single implementation. Argument
  # checking and the labels_offs default live there, so the two paths cannot
  # drift apart again. The only behavioural difference kept here is the legacy
  # shuffling contract -- the whole dataset once, never the training portion
  # per epoch -- which is what the C loop this used to call did.
  hist <- ggml_fit_opt_multi(
    sched = sched, ctx_compute = ctx_compute, inputs = inputs,
    outputs = outputs, dataset = dataset,
    loss_types = loss_types, loss_weights = loss_weights,
    labels_offs = labels_offs, optimizer = optimizer,
    nepoch = nepoch, nbatch_logical = nbatch_logical,
    val_split = val_split,
    shuffle = FALSE, shuffle_all = TRUE,
    callbacks = list(), silent = silent
  )

  # With several heads there is no aggregate accuracy (see ggml_fit_opt_multi):
  # the train_accuracy / val_accuracy entries are absent, head_accuracy holds
  # the per-head values.
  res <- list(train_loss     = hist$train_loss,
              train_accuracy = hist$train_accuracy,
              val_loss       = hist$val_loss,
              val_accuracy   = hist$val_accuracy,
              head_loss      = attr(hist, "head_loss"),
              head_accuracy  = attr(hist, "head_accuracy"))
  Filter(Negate(is.null), res)
}

#' @rdname ggml_opt_dataset
#' @param labels_off Offset of this head within a label row, 0-based, in elements
#' @export
ggml_opt_dataset_get_batch_head <- function(dataset, data_batch, labels_batch,
                                            labels_off, ibatch) {
  invisible(.Call("R_ggml_opt_dataset_get_batch_head",
                  dataset, data_batch, labels_batch,
                  as.numeric(labels_off), as.numeric(ibatch)))
}

# ============================================================================
# Additional Functions
# ============================================================================

#' Get gradient accumulator for a tensor
#'
#' Returns the gradient accumulator tensor for a node from the forward graph.
#'
#' @param opt_ctx External pointer to optimizer context
#' @param node External pointer to tensor node
#' @return External pointer to gradient accumulator tensor, or NULL if not found
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_grad_acc <- function(opt_ctx, node) {
  .Call("R_ggml_opt_grad_acc", opt_ctx, node)
}

#' @rdname ggml_opt_result
#' @export
ggml_opt_result_pred <- function(result) {
  .Call("R_ggml_opt_result_pred", result)
}

#' Prepare allocation for non-static graphs
#'
#' Must be called before ggml_opt_alloc when not using static graphs.
#' Sets up the optimizer context with the computation graph and input/output tensors.
#'
#' @param opt_ctx External pointer to optimizer context
#' @param ctx_compute Compute context for temporary tensors
#' @param graph Computation graph (from ggml_build_forward_expand)
#' @param inputs Input tensor
#' @param outputs Output tensor
#' @return NULL invisibly
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_prepare_alloc <- function(opt_ctx, ctx_compute, graph, inputs, outputs) {
  invisible(.Call("R_ggml_opt_prepare_alloc", opt_ctx, ctx_compute, graph, inputs, outputs))
}

#' Run one training epoch
#'
#' Performs training on the front portion of the dataset and evaluation
#' on the back portion. This gives more control than ggml_opt_fit.
#'
#' @param opt_ctx External pointer to optimizer context
#' @param dataset External pointer to dataset
#' @param result_train Result object to accumulate training stats (or NULL)
#' @param result_eval Result object to accumulate evaluation stats (or NULL)
#' @param idata_split Data index at which to split training and evaluation
#' @param callback_train Callback for training: TRUE for progress bar, FALSE for none,
#'   or a function(train, ibatch, ibatch_max, t_start_us, result)
#' @param callback_eval Callback for evaluation: TRUE for progress bar, FALSE for none,
#'   or a function(train, ibatch, ibatch_max, t_start_us, result)
#' @param dropout_masks Stochastic dropout masks of the graph, as the model
#'   builders return them (\code{graph_info$dropout_masks}), or \code{NULL}.
#'   They are redrawn before every training batch and set to the identity for
#'   the evaluation part.
#' @param batch_rec Per-batch statistics recorder, or \code{NULL} (default).
#'   Set by the \code{ggml_fit()} loops when a callback asks for batch
#'   statistics (\code{\link{ggml_callback_cost_tracker}}); not for direct use.
#' @return NULL invisibly
#' @export
#' @seealso \link{ggmlR-optimization}
#' @examples
#' # Requires full optimizer setup - see ggml_opt_fit() for simpler API
#' if (FALSE) {
#' result_train <- ggml_opt_result_init()
#' result_eval <- ggml_opt_result_init()
#' ggml_opt_epoch(opt_ctx, dataset, result_train, result_eval,
#'                idata_split = 900, callback_train = TRUE)
#' ggml_opt_result_free(result_train)
#' ggml_opt_result_free(result_eval)
#' }
ggml_opt_epoch <- function(opt_ctx, dataset, result_train = NULL, result_eval = NULL,
                           idata_split, callback_train = TRUE, callback_eval = TRUE,
                           dropout_masks = NULL, batch_rec = NULL) {
  invisible(.Call("R_ggml_opt_epoch", opt_ctx, dataset, result_train, result_eval,
                  as.numeric(idata_split), callback_train, callback_eval,
                  nn_dropout_spec(dropout_masks), batch_rec))
}

# Stochastic dropout masks -> the spec the C side takes: the mask tensors, their
# rates, and a seed drawn from R's RNG (two 31-bit halves), so set.seed()
# reproduces the masks. NULL when there are none.
nn_dropout_spec <- function(dropout_masks, draw_seed = TRUE) {
  if (!length(dropout_masks)) return(NULL)
  dropout_masks <- unname(dropout_masks)
  list(masks = lapply(dropout_masks, function(d) d[["mask"]]),
       rates = vapply(dropout_masks, function(d) as.numeric(d[["rate"]]), numeric(1)),
       seed  = if (draw_seed) floor(stats::runif(2L) * 2^31) else c(0, 0))
}

# Set the masks once: train = TRUE draws fresh Bernoulli masks, FALSE the
# identity (1 - rate, undone by the layer's 1/(1 - rate) scale) and leaves R's
# RNG alone. For the R-side loops -- trainer, generator, functional per-batch.
nn_dropout_fill <- function(dropout_masks, train) {
  spec <- nn_dropout_spec(dropout_masks, draw_seed = isTRUE(train))
  if (!is.null(spec)) .Call("R_ggml_dropout_fill", spec, isTRUE(train), PACKAGE = "ggmlR")
  invisible(NULL)
}

# ============================================================================
# Low-level: init optimizer context for R-side epoch loop
# ============================================================================

#' Initialize optimizer context for R-side epoch loop
#'
#' Returns a list with `opt_ctx` and `lr_ud` (learning rate userdata pointer).
#' Use `ggml_opt_set_lr()` to update LR between epochs.
#' The optimizer state (momentum) is preserved across epochs.
#'
#' @param sched Backend scheduler
#' @param loss_type Loss type constant
#' @param optimizer Optimizer type constant
#' @param opt_period Gradient accumulation period
#' @param ctx_compute Compute context (for static graphs)
#' @param inputs Input tensor (for static graphs)
#' @param outputs Output tensor (for static graphs)
#' @param loss_mask_ne0 Width of the weighted-MSE weight tensor: \code{NULL} or
#'   1 for per-datapoint weights, or the output width for a per-output mask.
#'   Ignored by every other loss type.
#' @param max_grad_norm Clip gradients by their global L2 norm before each
#'   optimizer step: \code{NULL}, \code{Inf} or 0 = off, otherwise a positive number.
#' @param weight_decay Decoupled weight decay, in \code{[0, 1]}; 0 turns it off.
#'   Applied to trainable parameters only, so frozen weights are not decayed.
#' @param loss_ext \code{NULL} (defaults) or a list of loss extensions, every
#'   per-head entry holding one value per output head:
#'   \describe{
#'     \item{\code{label_smoothing}}{numeric, \code{eps} in \code{[0, 1)}: the
#'       target becomes \code{y * (1 - eps) + eps / C}.}
#'     \item{\code{focal_gamma}}{numeric, \code{>= 0}: focal factor
#'       \code{(1 - p)^gamma}, applied to every class with weight \code{q_c}
#'       (Keras convention).}
#'     \item{\code{focal_alpha}}{list of numeric vectors (one weight per
#'       class, finite, \code{>= 0}) or \code{NULL}. Each class term is scaled,
#'       but the loss is still divided by the number of rows -- not by the
#'       summed weight of the true classes as in PyTorch's weighted mean -- so
#'       the scale of the loss differs from PyTorch's \code{weight=}.}
#'     \item{\code{custom_fns}}{list of functions or \code{NULL}, for
#'       \code{ggml_opt_loss_type_custom()} heads. Called once per head at
#'       init as \code{f(ctx, y_pred, y_true, head)} and must return a scalar
#'       F32 tensor built with ggml ops in \code{ctx}. It must be pure: it is
#'       never called again, all graphs derive from that one call. The batch
#'       reduction (mean or sum) is up to the function; ggml-opt only divides
#'       by \code{opt_period}. The tensors it sees are invalid once init
#'       returns. It may not create constant (leaf) tensors -- the context has
#'       no data buffer. Scalar constants go into ops as arguments:
#'       \code{ggml_scale(ctx, x, s)} for \code{x * s},
#'       \code{ggml_scale_bias(ctx, x, s, b)} for \code{x * s + b} (e.g. an
#'       epsilon before a log:
#'       \code{ggml_log(ctx, ggml_scale_bias(ctx, p, 1 - 2 * eps, eps))});
#'       tensor-valued constants must come in through the labels. Every op
#'       used must have a backward pass (\code{ggml_clamp}, for one, has
#'       none).}
#'     \item{\code{custom_max_nodes}}{tensor budget per custom head (default
#'       256); going over it is an error at init.}
#'   }
#'   The three cross-entropy entries apply to cross-entropy heads only.
#' @return List with elements `opt_ctx` and `lr_ud`
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_init_for_fit <- function(sched, loss_type, optimizer = ggml_opt_optimizer_type_adamw(),
                                   opt_period = 1L, ctx_compute = NULL,
                                   inputs = NULL, outputs = NULL,
                                   loss_mask_ne0 = NULL,
                                   weight_decay = 0,
                                   max_grad_norm = NULL,
                                   loss_ext = NULL) {
  weight_decay <- nn_check_weight_decay(weight_decay)  # before the context exists
  loss_ext <- nn_check_loss_ext(loss_ext, as.integer(loss_type))
  res <- .Call("R_ggml_opt_init_for_fit",
        sched, as.integer(loss_type), as.integer(optimizer), as.integer(opt_period),
        ctx_compute, inputs, outputs,
        if (is.null(loss_mask_ne0)) NULL else as.numeric(loss_mask_ne0),
        nn_check_max_grad_norm(max_grad_norm), loss_ext)
  nn_opt_apply_weight_decay(res$lr_ud, weight_decay)
  res
}

#' Initialize a multi-output optimizer context for an R-side epoch loop
#'
#' Multi-output counterpart of \code{ggml_opt_init_for_fit()}. Returns the same
#' \code{opt_ctx}/\code{lr_ud} pair, so \code{ggml_opt_set_lr()} and hence LR
#' schedulers work identically; in addition it records each head's loss type,
#' weight and label offset, which \code{ggml_opt_fit_multi()} would otherwise
#' set internally.
#'
#' @param sched Backend scheduler
#' @param loss_types Integer vector of loss type constants, one per head
#' @param loss_weights Numeric vector of head weights, one per head
#' @param labels_offs Numeric vector of 0-based label offsets, one per head
#' @param optimizer Optimizer type constant
#' @param opt_period Gradient accumulation period
#' @param ctx_compute Compute context holding the model graph
#' @param inputs Input tensor
#' @param outputs List of output tensors, one per head
#' @param weight_decay As for \code{ggml_opt_init_for_fit()}.
#' @param max_grad_norm As for \code{ggml_opt_init_for_fit()}.
#' @param loss_ext As for \code{ggml_opt_init_for_fit()}, one entry per head.
#' @return List with elements `opt_ctx` and `lr_ud`
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_init_for_fit_multi <- function(sched, loss_types, loss_weights, labels_offs,
                                        optimizer = ggml_opt_optimizer_type_adamw(),
                                        opt_period = 1L, ctx_compute = NULL,
                                        inputs = NULL, outputs = NULL,
                                        weight_decay = 0,
                                        max_grad_norm = NULL,
                                        loss_ext = NULL) {
  if (!is.list(outputs)) outputs <- list(outputs)
  weight_decay <- nn_check_weight_decay(weight_decay)
  loss_ext <- nn_check_loss_ext(loss_ext, as.integer(loss_types))
  res <- .Call("R_ggml_opt_init_for_fit_multi",
        sched, as.integer(loss_types), as.numeric(loss_weights), as.numeric(labels_offs),
        as.integer(optimizer), as.integer(opt_period),
        ctx_compute, inputs, outputs,
        nn_check_max_grad_norm(max_grad_norm), loss_ext)
  nn_opt_apply_weight_decay(res$lr_ud, weight_decay)
  res
}

# Validates loss_ext (see ggml_opt_init_for_fit) against the head loss types,
# so that bad values stop here with an R message rather than at a ggml assert.
# Returns NULL when nothing deviates from the defaults, so the C side builds
# the unchanged graph. The number of classes is checked in C, where the
# outputs are known.
nn_check_loss_ext <- function(loss_ext, loss_types) {
  if (is.null(loss_ext)) return(NULL)
  if (!is.list(loss_ext))
    stop("'loss_ext' must be a list or NULL", call. = FALSE)
  known <- c("label_smoothing", "focal_gamma", "focal_alpha",
             "custom_fns", "custom_max_nodes")
  bad <- setdiff(names(loss_ext), known)
  if (length(bad) || is.null(names(loss_ext)) && length(loss_ext))
    stop("'loss_ext': unknown or unnamed entries: ",
         paste(bad, collapse = ", "), call. = FALSE)
  n  <- length(loss_types)
  ce <- loss_types %in% c(ggml_opt_loss_type_cross_entropy(),
                          ggml_opt_loss_type_sparse_cross_entropy())
  per_head_num <- function(x, nm, ok, what) {
    if (is.null(x)) return(NULL)
    if (!is.numeric(x) || length(x) != n || anyNA(x) || any(!is.finite(x)) || !all(ok(x)))
      stop(sprintf("'%s' must be %d finite number(s) %s", nm, n, what), call. = FALSE)
    if (any(x[!ce] != 0))
      stop(sprintf("'%s' applies to cross-entropy heads only", nm), call. = FALSE)
    as.numeric(x)
  }
  out <- list(
    label_smoothing = per_head_num(loss_ext$label_smoothing, "label_smoothing",
                                   function(x) x >= 0 & x < 1, "in [0, 1)"),
    focal_gamma     = per_head_num(loss_ext$focal_gamma, "focal_gamma",
                                   function(x) x >= 0, ">= 0"))
  a <- loss_ext$focal_alpha
  if (!is.null(a)) {
    if (!is.list(a) || length(a) != n)
      stop(sprintf("'focal_alpha' must be a list with %d entr(y/ies)", n), call. = FALSE)
    for (i in seq_len(n)) {
      ai <- a[[i]]
      if (is.null(ai)) next
      if (!ce[i]) stop("'focal_alpha' applies to cross-entropy heads only", call. = FALSE)
      if (!is.numeric(ai) || !length(ai) || any(!is.finite(ai)) || any(ai < 0))
        stop(sprintf("'focal_alpha[[%d]]' must be finite numbers >= 0, one per class", i),
             call. = FALSE)
      a[[i]] <- as.numeric(ai)
    }
    if (!all(vapply(a, is.null, logical(1)))) out$focal_alpha <- a
  }
  is_custom <- loss_types == ggml_opt_loss_type_custom()
  f <- loss_ext$custom_fns
  if (any(is_custom) || !is.null(f)) {
    if (!is.list(f) || length(f) != n)
      stop(sprintf("'custom_fns' must be a list with %d entr(y/ies)", n), call. = FALSE)
    for (i in seq_len(n)) {
      if (is_custom[i] && !is.function(f[[i]]))
        stop(sprintf("output head %d uses a custom loss but custom_fns[[%d]] is not a function", i, i),
             call. = FALSE)
      if (!is_custom[i] && !is.null(f[[i]]))
        stop(sprintf("custom_fns[[%d]] is set but head %d does not use a custom loss", i, i),
             call. = FALSE)
    }
    out$custom_fns <- f
  }
  m <- loss_ext$custom_max_nodes
  if (!is.null(m)) {
    if (!is.numeric(m) || length(m) != 1L || !is.finite(m) || m < 1)
      stop("'custom_max_nodes' must be one positive number", call. = FALSE)
    out$custom_max_nodes <- as.numeric(m)
  }
  # Drop defaults: an all-zero smoothing/gamma is the same as not passing it.
  if (!is.null(out$label_smoothing) && all(out$label_smoothing == 0)) out$label_smoothing <- NULL
  if (!is.null(out$focal_gamma) && all(out$focal_gamma == 0)) out$focal_gamma <- NULL
  out <- out[!vapply(out, is.null, logical(1))]
  if (!length(out)) NULL else out
}

# Checks a weight decay and writes it into the optimizer userdata. ggml asserts
# 0 <= wd <= 1 and would abort the session on anything else.
nn_check_weight_decay <- function(weight_decay) {
  if (!is.numeric(weight_decay) || length(weight_decay) != 1L ||
      is.na(weight_decay) || weight_decay < 0 || weight_decay > 1)
    stop("'weight_decay' must be one number in [0, 1]", call. = FALSE)
  as.numeric(weight_decay)
}

# max_grad_norm for the ggml-opt global-norm clipping: NULL, Inf or 0 = off
# (returned as 0, which ggml-opt reads as off), otherwise a positive number.
nn_check_max_grad_norm <- function(max_grad_norm) {
  if (is.null(max_grad_norm)) return(0)
  if (!is.numeric(max_grad_norm) || length(max_grad_norm) != 1L ||
      is.na(max_grad_norm) || max_grad_norm < 0)
    stop("'max_grad_norm' must be NULL, Inf or one positive number", call. = FALSE)
  if (is.infinite(max_grad_norm)) return(0)
  as.numeric(max_grad_norm)
}

nn_opt_apply_weight_decay <- function(lr_ud, weight_decay) {
  weight_decay <- nn_check_weight_decay(weight_decay)
  if (weight_decay > 0) .Call("R_ggml_opt_set_wd", lr_ud, weight_decay)
  invisible(NULL)
}

#' Set learning rate in optimizer context
#'
#' Updates the LR used for subsequent backward passes.
#' Can be called between epochs to implement LR scheduling.
#'
#' @param lr_ud LR userdata pointer (from `ggml_opt_init_for_fit()$lr_ud`)
#' @param adamw_lr New AdamW learning rate (NA to keep current)
#' @param sgd_lr New SGD learning rate (NA to keep current)
#' @return NULL invisibly
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_set_lr <- function(lr_ud, adamw_lr = NA, sgd_lr = NA) {
  invisible(.Call("R_ggml_opt_set_lr", lr_ud, as.numeric(adamw_lr), as.numeric(sgd_lr)))
}

#' Get current learning rate from optimizer context
#'
#' @param lr_ud LR userdata pointer (from `ggml_opt_init_for_fit()$lr_ud`)
#' @return Named numeric vector with 'adamw' and 'sgd' LR values
#' @export
#' @seealso \link{ggmlR-optimization}
ggml_opt_get_lr <- function(lr_ud) {
  .Call("R_ggml_opt_get_lr", lr_ud)
}

# ============================================================================
# High-level: ggml_fit_opt() with R epoch loop and callbacks
# ============================================================================

#' Fit model with R-side epoch loop and callbacks
#'
#' Trains a model epoch by epoch in R, allowing callbacks for early stopping
#' and learning rate scheduling. Optimizer state (momentum) is preserved
#' across all epochs.
#'
#' @param sched Backend scheduler
#' @param ctx_compute Compute context (for temporary tensors)
#' @param inputs Input tensor with shape [ne_datapoint, batch_size]
#' @param outputs Output tensor with shape [ne_label, batch_size]
#' @param dataset Dataset created with `ggml_opt_dataset_init()`
#' @param loss_type Loss type (default: MSE)
#' @param optimizer Optimizer type (default: AdamW)
#' @param nepoch Number of epochs
#' @param nbatch_logical Logical batch size (for gradient accumulation)
#' @param val_split Fraction of data for validation (0.0 to 1.0)
#' @param shuffle Shuffle the training portion each epoch (default
#'   \code{TRUE}).  Set to \code{FALSE} for time series or to make a run
#'   exactly reproducible.
#' @param shuffle_all Shuffle the whole dataset once before the
#'   train/validation split is taken, so the validation portion is a random
#'   sample rather than the tail of the input.  Defaults to \code{shuffle}.
#'   Callers that append an explicit validation set to the data pass
#'   \code{FALSE}, since there the split is positional and must be preserved.
#' @param callbacks List of callback lists. Each element may have
#'   `on_train_begin(logs, state)` (once, before the first epoch),
#'   `on_epoch_begin(epoch, logs, state)` and/or `on_epoch_end(epoch, logs, state)`.
#'   Built-in factories: `ggml_callback_early_stopping()`,
#'   `ggml_schedule_step_decay()`, `ggml_schedule_cosine_decay()`,
#'   `ggml_schedule_reduce_on_plateau()`.
#'   `state` is a mutable environment with fields:
#'   `stop` (set TRUE to stop training), `lr_ud`, `nepoch`.
#' @param silent Whether to suppress per-epoch progress output
#' @param loss_mask_ne0 Width of the weighted-MSE weight tensor: \code{NULL} or
#'   1 for per-datapoint weights, or the output width for a per-output mask.
#'   Ignored by every other loss type.
#' @param before_epoch Optional \code{function(epoch, idata_split)} called
#'   before each epoch's training pass, after the per-epoch shuffle; used by
#'   \code{ggml_fit(augment = )} to rewrite the training rows of the dataset.
#' @param dropout_masks Stochastic dropout masks of the graph
#'   (\code{graph_info$dropout_masks}), redrawn per training batch; see
#'   \code{\link{ggml_opt_epoch}}.
#' @param max_grad_norm Global-norm gradient clipping, as for
#'   \code{\link{ggml_opt_init_for_fit}}; \code{NULL} = off.
#' @param weight_decay Decoupled weight decay in \code{[0, 1]}, as for
#'   \code{\link{ggml_opt_init_for_fit}}; 0 turns it off.
#' @return Data frame with columns epoch, train_loss, train_accuracy, val_loss, val_accuracy
#' @export
#' @seealso \link{ggmlR-optimization}
#' @examples
#' if (FALSE) {
#' history <- ggml_fit_opt(sched, ctx_compute, inputs, outputs, dataset,
#'   nepoch = 50, val_split = 0.2,
#'   callbacks = list(
#'     ggml_callback_early_stopping(monitor = "val_loss", patience = 5),
#'     ggml_schedule_cosine_decay()
#'   ))
#' }
ggml_fit_opt <- function(sched, ctx_compute, inputs, outputs, dataset,
                     loss_type   = ggml_opt_loss_type_mse(),
                     optimizer   = ggml_opt_optimizer_type_adamw(),
                     nepoch      = 10L,
                     nbatch_logical = 32L,
                     val_split   = 0.0,
                     shuffle     = TRUE,
                     shuffle_all = shuffle,
                     callbacks   = list(),
                     silent      = FALSE,
                     loss_mask_ne0 = NULL,
                     weight_decay = 0,
                     max_grad_norm = NULL,
                     dropout_masks = NULL,
                     before_epoch = NULL) {

  # --- compute parameters (same as R_ggml_opt_fit) ---
  ndata <- as.integer(ggml_opt_dataset_ndata(dataset))
  nbatch_physical <- .ggml_input_batch_size(inputs, dataset)
  # A logical batch smaller than the graph's physical batch cannot be honoured:
  # the forward pass always consumes nbatch_physical samples, so treat that as
  # the floor rather than deriving an opt_period of 1 from a ratio below one.
  nbatch_logical  <- as.integer(max(nbatch_logical, nbatch_physical))
  opt_period      <- as.integer(max(1L, nbatch_logical %/% nbatch_physical))
  nbatches_logical  <- ndata %/% nbatch_logical
  ibatch_split    <- as.integer(floor((1.0 - val_split) * nbatches_logical) * opt_period)
  # Never split past the end of the dataset: ggml_opt_dataset_shuffle() asserts
  # idata <= ndata, and rounding in the product above can overshoot when ndata
  # is not a whole number of logical batches.
  idata_split     <- min(as.integer(ibatch_split * nbatch_physical), ndata)

  # --- init optimizer context (preserves momentum across epochs) ---
  ctx_list <- ggml_opt_init_for_fit(
    sched, loss_type, optimizer, opt_period,
    ctx_compute, inputs, outputs, loss_mask_ne0,
    weight_decay = weight_decay,
    max_grad_norm = max_grad_norm
  )
  opt_ctx <- ctx_list$opt_ctx
  lr_ud   <- ctx_list$lr_ud
  on.exit({
    ggml_opt_free(opt_ctx)
  }, add = TRUE)

  # --- shuffle all data once at start ---
  # Done before the train/val split is applied, so the validation portion is a
  # random sample rather than whatever happened to sit at the end of the input.
  if (shuffle_all && nbatch_logical < ndata) {
    ggml_opt_dataset_shuffle(opt_ctx, dataset, -1)
  }

  result_train <- ggml_opt_result_init()
  result_eval  <- ggml_opt_result_init()
  on.exit({
    ggml_opt_result_free(result_train)
    ggml_opt_result_free(result_eval)
  }, add = TRUE)

  # --- mutable state shared with callbacks ---
  state <- new.env(parent = emptyenv())
  state$stop   <- FALSE
  state$lr_ud  <- lr_ud
  state$nepoch <- as.integer(nepoch)

  # --- history ---
  hist <- vector("list", nepoch)

  .ggml_cb_attach(state, opt_ctx, .ggml_dataset_state(opt_ctx, dataset))
  batch_rec <- .ggml_cb_batch_setup(callbacks, state, sched, opt_ctx)
  .ggml_cb_train_begin(callbacks, state)
  for (epoch in .ggml_fit_epochs(nepoch)) {
    # Pick up a ggml_set_n_threads() issued after the scheduler was built --
    # the single C entry points sync once before their loop, an R loop has no
    # equivalent moment.
    .ggml_sched_sync_threads(sched)

    # shuffle training portion (leaves the validation tail untouched)
    if (shuffle && nbatch_logical < idata_split) {
      ggml_opt_dataset_shuffle(opt_ctx, dataset, idata_split)
    }

    ggml_opt_result_reset(result_train)
    ggml_opt_result_reset(result_eval)

    logs <- list()

    # on_epoch_begin callbacks
    for (cb in callbacks) {
      if (is.function(cb$on_epoch_begin))
        cb$on_epoch_begin(epoch, logs, state)
      if (isTRUE(state$stop)) break
    }
    if (isTRUE(state$stop)) break

    if (!silent) message(sprintf("Epoch %d/%d", epoch, nepoch))

    # Per-epoch data hook (ggml_fit(augment = )): before the epoch's RNG draws
    # for dropout, so the order of R RNG use is fixed: augment, then dropout.
    if (!is.null(before_epoch)) before_epoch(epoch, idata_split)

    cb_progress <- if (silent) FALSE else TRUE
    .ggml_cb_batch_reset(batch_rec)
    ggml_opt_epoch(opt_ctx, dataset, result_train, result_eval,
                   idata_split,
                   callback_train = cb_progress,
                   callback_eval  = cb_progress,
                   dropout_masks  = dropout_masks,
                   batch_rec      = batch_rec)

    # collect metrics
    train_loss_res <- ggml_opt_result_loss(result_train)
    train_acc_res  <- ggml_opt_result_accuracy(result_train)

    logs$train_loss     <- train_loss_res[["loss"]]
    logs$train_accuracy <- train_acc_res[["accuracy"]]

    if (val_split > 0) {
      val_loss_res  <- ggml_opt_result_loss(result_eval)
      val_acc_res   <- ggml_opt_result_accuracy(result_eval)
      logs$val_loss     <- val_loss_res[["loss"]]
      logs$val_accuracy <- val_acc_res[["accuracy"]]
    } else {
      logs$val_loss     <- NA_real_
      logs$val_accuracy <- NA_real_
    }

    hist[[epoch]] <- c(epoch = epoch, logs)

    if (!silent) {
      message(sprintf("  train_loss=%.4f  train_acc=%.4f  val_loss=%s  val_acc=%s",
                      logs$train_loss, logs$train_accuracy,
                      if (is.na(logs$val_loss)) "NA" else sprintf("%.4f", logs$val_loss),
                      if (is.na(logs$val_accuracy)) "NA" else sprintf("%.4f", logs$val_accuracy)))
    }

    .ggml_cb_batch_collect(batch_rec, state)
    # on_epoch_end callbacks
    for (cb in callbacks) {
      if (is.function(cb$on_epoch_end))
        cb$on_epoch_end(epoch, logs, state)
      if (isTRUE(state$stop)) break
    }
    .ggml_cb_after_epoch(callbacks, epoch, logs, state)
    if (isTRUE(state$stop)) break
  }

  .ggml_cb_train_end(callbacks, state)

  # --- build history data frame ---
  filled <- Filter(Negate(is.null), hist)
  if (length(filled) == 0) {
    return(data.frame(epoch = integer(0), train_loss = numeric(0),
                      train_accuracy = numeric(0), val_loss = numeric(0),
                      val_accuracy = numeric(0)))
  }
  do.call(rbind.data.frame, lapply(filled, function(x) as.data.frame(as.list(x))))
}

# ============================================================================
# High-level: ggml_fit_opt_multi() -- multi-output R epoch loop with callbacks
# ============================================================================

#' Fit a multi-output model with an R-side epoch loop and callbacks
#'
#' Multi-output counterpart of \code{ggml_fit_opt()}. Each output head has its
#' own labels, loss type and weight; the optimized total is
#' \code{sum(loss_weights[i] * loss_i)}. Because the epoch loop runs in R, this
#' path supports callbacks (early stopping, LR schedulers) and the
#' \code{shuffle}/\code{shuffle_all} controls, which the single C call
#' \code{ggml_opt_fit_multi()} cannot offer.
#'
#' All heads share the dataset's datapoints. The dataset's labels hold every
#' head's labels concatenated along the first dimension: head \code{i} occupies
#' \code{labels_offs[i] + seq_len(width_i)} of each label row.
#'
#' @param sched Backend scheduler
#' @param ctx_compute Compute context holding the model graph
#' @param inputs Input tensor with shape [ne_datapoint, batch_size]
#' @param outputs List of output tensors, one per head
#' @param dataset Dataset with data and concatenated labels
#' @param loss_types Integer vector of loss type constants, one per head
#' @param loss_weights Numeric vector of head weights (default: all 1)
#' @param labels_offs Numeric vector of 0-based label offsets, one per head.
#'   Defaults to laying the heads out back to back in head order, using each
#'   head's \code{ne[0]} as its width.
#' @param head_names Character vector naming the heads, one per head, used for
#'   the per-head keys in \code{logs} and as the column names of the returned
#'   matrices. Defaults to \code{head_1}, \code{head_2}, ... Callers that have
#'   real output names should pass them, so a callback's \code{monitor=} matches
#'   what the training history shows.
#' @param optimizer Optimizer type (default: AdamW)
#' @param nepoch Number of epochs
#' @param nbatch_logical Logical batch size (for gradient accumulation)
#' @param val_split Fraction of data for validation (0.0 to 1.0)
#' @param shuffle Shuffle the training portion each epoch (default
#'   \code{TRUE}).  Set to \code{FALSE} for time series or to make a run
#'   exactly reproducible.
#' @param shuffle_all Shuffle the whole dataset once before the
#'   train/validation split is taken, so the validation portion is a random
#'   sample rather than the tail of the input.  Defaults to \code{shuffle}.
#' @param callbacks List of callback lists, as for \code{ggml_fit_opt()}. Each
#'   element may have `on_train_begin(logs, state)` (once, before the first
#'   epoch), `on_epoch_begin(epoch, logs, state)` and/or
#'   `on_epoch_end(epoch, logs, state)`. `state` is a mutable environment with
#'   `stop`, `lr_ud` and `nepoch`. `logs` carries the aggregate metrics
#'   (`train_loss`, `val_loss`, and with a single head also `train_accuracy`,
#'   `val_accuracy` -- several heads have no aggregate accuracy) and, for each
#'   head, `train_<head>_loss`, `train_<head>_accuracy`, `val_<head>_loss` and
#'   `val_<head>_accuracy` -- so a scheduler or early stopping can monitor one
#'   head rather than the total. Both phases are prefixed, so a head named
#' @param before_epoch Optional \code{function(epoch, idata_split)} called
#'   before each epoch's training pass, after the per-epoch shuffle; used by
#'   \code{ggml_fit(augment = )} to rewrite the training rows of the dataset.
#'   `val_x` cannot collide with another head's validation key. Per-head
#'   validation keys are `NA` when `val_split` is 0, and accuracy keys are `NA`
#'   for heads whose loss is not cross-entropy.
#' @param silent Whether to suppress per-epoch progress output
#' @param dropout_masks Stochastic dropout masks of the graph
#'   (\code{graph_info$dropout_masks}), redrawn per training batch; see
#'   \code{\link{ggml_opt_epoch}}.
#' @param max_grad_norm Global-norm gradient clipping, as for
#'   \code{\link{ggml_opt_init_for_fit}}; \code{NULL} = off.
#' @param weight_decay Decoupled weight decay in \code{[0, 1]}, as for
#'   \code{\link{ggml_opt_init_for_fit}}; 0 turns it off.
#' @return Data frame with columns epoch, train_loss, train_accuracy, val_loss,
#'   val_accuracy (with several heads only epoch, train_loss, val_loss: there is
#'   no aggregate accuracy) -- one row per epoch actually run, so a callback that stops
#'   early shortens it. The per-head metrics come as attributes rather than
#'   columns, since they are matrices, each [nepoch_run x n_head] with columns
#'   named after the heads: \code{attr(h, "head_loss")},
#'   \code{attr(h, "head_accuracy")}, \code{attr(h, "val_head_loss")} and
#'   \code{attr(h, "val_head_accuracy")}, plus \code{attr(h, "head_names")}.
#' @export
#' @seealso \link{ggmlR-optimization}
#' @examples
#' if (FALSE) {
#' history <- ggml_fit_opt_multi(sched, ctx_compute, inputs, list(out_a, out_b),
#'   dataset, loss_types = c(ggml_opt_loss_type_mse(), ggml_opt_loss_type_mse()),
#'   nepoch = 50, val_split = 0.2,
#'   callbacks = list(ggml_callback_early_stopping(monitor = "val_loss", patience = 5)))
#' attr(history, "head_loss")
#' }
ggml_fit_opt_multi <- function(sched, ctx_compute, inputs, outputs, dataset,
                               loss_types,
                               loss_weights = rep(1, length(outputs)),
                               labels_offs = NULL,
                               head_names  = NULL,
                               optimizer   = ggml_opt_optimizer_type_adamw(),
                               nepoch      = 10L,
                               nbatch_logical = 32L,
                               val_split   = 0.0,
                               shuffle     = TRUE,
                               shuffle_all = shuffle,
                               callbacks   = list(),
                               silent      = FALSE,
                               weight_decay = 0,
                               max_grad_norm = NULL,
                               dropout_masks = NULL,
                               before_epoch = NULL) {

  if (!is.list(outputs)) outputs <- list(outputs)
  n_head <- length(outputs)
  if (n_head < 1L) {
    stop("'outputs' must contain at least one output head.")
  }
  if (length(loss_types) != n_head) {
    stop(sprintf("'loss_types' must have one entry per output head (%d given, %d expected).",
                 length(loss_types), n_head))
  }
  if (length(loss_weights) != n_head) {
    stop(sprintf("'loss_weights' must have one entry per output head (%d given, %d expected).",
                 length(loss_weights), n_head))
  }

  # Default layout: heads laid out back to back in the label rows, in order.
  # Widths come from each head's ne[0], matching how the caller must have built
  # the concatenated labels.
  if (is.null(labels_offs)) {
    widths      <- vapply(outputs, function(o) ggml_tensor_shape(o)[1L], numeric(1))
    labels_offs <- c(0, cumsum(widths))[seq_len(n_head)]
  }
  if (length(labels_offs) != n_head) {
    stop(sprintf("'labels_offs' must have one entry per output head (%d given, %d expected).",
                 length(labels_offs), n_head))
  }

  # Names the per-head metrics are reported under in `logs`. The caller passes
  # the model's output names so a callback's monitor= matches what the training
  # history shows; standing alone, the heads are just numbered.
  if (is.null(head_names)) {
    head_names <- paste0("head_", seq_len(n_head))
  }
  head_names <- as.character(head_names)
  if (length(head_names) != n_head) {
    stop(sprintf("'head_names' must have one entry per output head (%d given, %d expected).",
                 length(head_names), n_head))
  }
  if (anyNA(head_names) || any(!nzchar(head_names))) {
    stop("'head_names' must not contain NA or empty strings.")
  }
  if (anyDuplicated(head_names)) {
    stop("'head_names' must be unique: ",
         paste(unique(head_names[duplicated(head_names)]), collapse = ", "))
  }

  nepoch <- as.integer(nepoch)

  # --- batching parameters (same derivation as ggml_fit_opt) ---
  ndata <- as.integer(ggml_opt_dataset_ndata(dataset))
  nbatch_physical <- .ggml_input_batch_size(inputs, dataset)
  nbatch_logical  <- as.integer(max(nbatch_logical, nbatch_physical))
  opt_period      <- as.integer(max(1L, nbatch_logical %/% nbatch_physical))
  nbatches_logical <- ndata %/% nbatch_logical
  ibatch_split    <- as.integer(floor((1.0 - val_split) * nbatches_logical) * opt_period)
  idata_split     <- min(as.integer(ibatch_split * nbatch_physical), ndata)

  # --- init optimizer context (preserves momentum across epochs) ---
  ctx_list <- ggml_opt_init_for_fit_multi(
    sched, loss_types, loss_weights, labels_offs,
    optimizer, opt_period, ctx_compute, inputs, outputs,
    weight_decay = weight_decay,
    max_grad_norm = max_grad_norm
  )
  opt_ctx <- ctx_list$opt_ctx
  lr_ud   <- ctx_list$lr_ud
  on.exit({
    ggml_opt_free(opt_ctx)
  }, add = TRUE)

  # --- shuffle all data once at start, before the train/val split ---
  if (shuffle_all && nbatch_logical < ndata) {
    ggml_opt_dataset_shuffle(opt_ctx, dataset, -1)
  }

  result_train <- ggml_opt_result_init()
  result_eval  <- ggml_opt_result_init()
  on.exit({
    ggml_opt_result_free(result_train)
    ggml_opt_result_free(result_eval)
  }, add = TRUE)

  # --- mutable state shared with callbacks ---
  state <- new.env(parent = emptyenv())
  state$stop   <- FALSE
  state$lr_ud  <- lr_ud
  state$nepoch <- nepoch

  hist <- vector("list", nepoch)
  # With several heads there is no aggregate accuracy, as in Keras: the result's
  # accuracy reads head 0 only, so reporting it as "train_accuracy" passed one
  # head off as the whole model. Only the per-head train_<head>_accuracy keys
  # remain; the aggregate loss stays (it is the optimized weighted sum).
  multi_head <- n_head > 1L
  agg_keys <- if (multi_head) c("train_loss", "val_loss") else
    c("train_loss", "train_accuracy", "val_loss", "val_accuracy")
  # [epoch x head], columns named after the heads. Validation matrices stay
  # all-NA when val_split is 0.
  new_head_mat <- function() {
    matrix(NA_real_, nrow = nepoch, ncol = n_head,
           dimnames = list(NULL, head_names))
  }
  head_loss_mat     <- new_head_mat()
  head_acc_mat      <- new_head_mat()
  val_head_loss_mat <- new_head_mat()
  val_head_acc_mat  <- new_head_mat()
  epochs_run        <- 0L

  .ggml_cb_attach(state, opt_ctx, .ggml_dataset_state(opt_ctx, dataset))
  batch_rec <- .ggml_cb_batch_setup(callbacks, state, sched, opt_ctx)
  .ggml_cb_train_begin(callbacks, state)
  for (epoch in .ggml_fit_epochs(nepoch)) {
    # See ggml_fit_opt(): an R-side loop re-syncs the thread count itself.
    .ggml_sched_sync_threads(sched)

    # shuffle training portion (leaves the validation tail untouched)
    if (shuffle && nbatch_logical < idata_split) {
      ggml_opt_dataset_shuffle(opt_ctx, dataset, idata_split)
    }

    ggml_opt_result_reset(result_train)
    ggml_opt_result_reset(result_eval)

    logs <- list()

    for (cb in callbacks) {
      if (is.function(cb$on_epoch_begin))
        cb$on_epoch_begin(epoch, logs, state)
      if (isTRUE(state$stop)) break
    }
    if (isTRUE(state$stop)) break

    if (!silent) message(sprintf("Epoch %d/%d", epoch, nepoch))

    # Per-epoch data hook (ggml_fit(augment = )): before the epoch's RNG draws
    # for dropout, so the order of R RNG use is fixed: augment, then dropout.
    if (!is.null(before_epoch)) before_epoch(epoch, idata_split)

    cb_progress <- if (silent) FALSE else TRUE
    .ggml_cb_batch_reset(batch_rec)
    ggml_opt_epoch(opt_ctx, dataset, result_train, result_eval,
                   idata_split,
                   callback_train = cb_progress,
                   callback_eval  = cb_progress,
                   dropout_masks  = dropout_masks,
                   batch_rec      = batch_rec)

    train_loss_res <- ggml_opt_result_loss(result_train)
    logs$train_loss <- train_loss_res[["loss"]]
    if (!multi_head)
      logs$train_accuracy <- ggml_opt_result_accuracy(result_train)[["accuracy"]]

    if (val_split > 0) {
      val_loss_res <- ggml_opt_result_loss(result_eval)
      logs$val_loss <- val_loss_res[["loss"]]
      if (!multi_head)
        logs$val_accuracy <- ggml_opt_result_accuracy(result_eval)[["accuracy"]]
    } else {
      logs$val_loss <- NA_real_
      if (!multi_head) logs$val_accuracy <- NA_real_
    }

    # Per-head metrics, for the history matrices and for `logs`, so a callback
    # can monitor an individual head. A result holds heads only once an epoch
    # has accumulated into it, so guard on its own head count rather than
    # n_head. Both phases carry an explicit prefix -- "train_<head>_loss" and
    # "val_<head>_loss" -- so a head named "val_x" cannot collide with the
    # validation key of a head named "x".
    n_res_train <- ggml_opt_result_n_loss(result_train)
    n_res_val   <- if (val_split > 0) ggml_opt_result_n_loss(result_eval) else 0L
    for (i in seq_len(n_head)) {
      nm <- head_names[i]
      if (i <= n_res_train) {
        head_loss_mat[epoch, i] <- ggml_opt_result_loss_i(result_train, i)[["loss"]]
        head_acc_mat[epoch, i]  <- ggml_opt_result_accuracy_i(result_train, i)[["accuracy"]]
      }
      # unname(): the matrices carry the head names as column names, which a
      # scalar subset would drag along into `logs` -- callbacks compare these
      # against plain numbers, so they must stay bare.
      logs[[paste0("train_", nm, "_loss")]]     <- unname(head_loss_mat[epoch, i])
      logs[[paste0("train_", nm, "_accuracy")]] <- unname(head_acc_mat[epoch, i])

      if (i <= n_res_val) {
        val_head_loss_mat[epoch, i] <- ggml_opt_result_loss_i(result_eval, i)[["loss"]]
        val_head_acc_mat[epoch, i]  <- ggml_opt_result_accuracy_i(result_eval, i)[["accuracy"]]
      }
      logs[[paste0("val_", nm, "_loss")]]     <- unname(val_head_loss_mat[epoch, i])
      logs[[paste0("val_", nm, "_accuracy")]] <- unname(val_head_acc_mat[epoch, i])
    }

    # The data frame keeps only the aggregate columns -- the per-head metrics
    # are matrices and ride as attributes -- so `hist` is built from the
    # aggregates rather than from all of `logs`.
    hist[[epoch]] <- c(epoch = epoch, logs[agg_keys])
    epochs_run    <- epoch

    if (!silent) {
      fmt_na <- function(v) if (is.na(v)) "NA" else sprintf("%.4f", v)
      if (multi_head) {
        message(sprintf("  train_loss=%.4f  val_loss=%s",
                        logs$train_loss, fmt_na(logs$val_loss)))
      } else {
        message(sprintf("  train_loss=%.4f  train_acc=%.4f  val_loss=%s  val_acc=%s",
                        logs$train_loss, logs$train_accuracy,
                        fmt_na(logs$val_loss), fmt_na(logs$val_accuracy)))
      }
    }

    .ggml_cb_batch_collect(batch_rec, state)
    for (cb in callbacks) {
      if (is.function(cb$on_epoch_end))
        cb$on_epoch_end(epoch, logs, state)
      if (isTRUE(state$stop)) break
    }
    .ggml_cb_after_epoch(callbacks, epoch, logs, state)
    if (isTRUE(state$stop)) break
  }
  .ggml_cb_train_end(callbacks, state)

  filled <- Filter(Negate(is.null), hist)
  if (length(filled) == 0) {
    empty <- data.frame(epoch = integer(0), train_loss = numeric(0),
                        train_accuracy = numeric(0), val_loss = numeric(0),
                        val_accuracy = numeric(0))
    empty <- empty[c("epoch", agg_keys)]
    none <- matrix(NA_real_, nrow = 0, ncol = n_head,
                   dimnames = list(NULL, head_names))
    attr(empty, "head_loss")         <- none
    attr(empty, "head_accuracy")     <- none
    attr(empty, "val_head_loss")     <- none
    attr(empty, "val_head_accuracy") <- none
    attr(empty, "head_names")        <- head_names
    return(empty)
  }

  df <- do.call(rbind.data.frame, lapply(filled, function(x) as.data.frame(as.list(x))))
  # The per-head metrics are matrices, so they ride as attributes rather than
  # columns; a callback that stopped early trims them to the epochs actually run.
  # A resumed fit did not run the epochs before the checkpoint: their rows are
  # empty here, and ggml_fit(resume = ) puts the checkpoint's back.
  off  <- .ggml_fit_resume_epoch()
  keep <- seq.int(off + 1L, length.out = max(0L, epochs_run - off))
  attr(df, "head_loss")         <- head_loss_mat[keep, , drop = FALSE]
  attr(df, "head_accuracy")     <- head_acc_mat[keep, , drop = FALSE]
  attr(df, "val_head_loss")     <- val_head_loss_mat[keep, , drop = FALSE]
  attr(df, "val_head_accuracy") <- val_head_acc_mat[keep, , drop = FALSE]
  attr(df, "head_names")        <- head_names
  df
}

# Internal helper: re-apply the current ggml_set_n_threads() setting to the
# scheduler's CPU backends.
#
# A backend gets the thread count when it is created, and the single C entry
# points (ggml_opt_fit, ggml_opt_fit_multi) re-sync once before their loop. An
# R-side epoch loop has no such moment, so it calls this before each epoch:
# without it, a ggml_set_n_threads() issued after the scheduler was built --
# or between building the model and training it -- would be silently ignored
# for the whole run. Cheap: it walks the scheduler's backends, a handful at
# most, once per epoch.
.ggml_sched_sync_threads <- function(sched) {
  if (is.null(sched)) return(invisible(NULL))
  invisible(.Call("R_ggml_sched_sync_threads", sched))
}

# Internal helper: how many datapoints the input tensor holds per forward pass.
#
# The batch axis cannot be read off the tensor alone. ggml_tensor_shape() always
# returns four ne[] entries, so its last element is ne[3] whatever the rank --
# right for a 4-D [W, H, C, N] input, but a dense [features, N] keeps its batch
# in ne[1] and a sequence [size, seq, N] in ne[2], both reporting ne[3] == 1.
# Falling back to ggml_n_dims() does not help either: ggml treats a trailing unit
# dimension as absent, so a batch of 1 makes [W, H, C, 1] look 3-D and the count
# would come off the channel axis.
#
# The dataset carries the one piece of information that disambiguates this --
# ne_datapoint, the size of a single sample -- so divide by it.
.ggml_input_batch_size <- function(tensor_ptr, dataset) {
  ne_datapoint <- ggml_tensor_shape(ggml_opt_dataset_data(dataset))[1]
  if (is.na(ne_datapoint) || ne_datapoint <= 0) return(1L)
  as.integer(max(1, ggml_nelements(tensor_ptr) %/% ne_datapoint))
}
