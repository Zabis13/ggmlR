#' @name LearnerClassifGGML
#' @title mlr3 Classification Learner for ggmlR
#'
#' @description
#' An \code{\link[mlr3:LearnerClassif]{mlr3::LearnerClassif}} that trains and
#' predicts with a ggmlR sequential neural network. The network architecture is
#' provided by the user through the \code{model_fn} field; if left \code{NULL},
#' a default MLP built by \code{\link{ggml_default_mlp}} is used.
#'
#' @section Feature types:
#' \code{numeric}, \code{integer} and \code{logical} features are used as
#' numbers (logical as 1/0). \code{factor}, \code{ordered} and \code{character}
#' features become entity embeddings inside the network: one table per feature
#' of \code{min(embed_dim_max, ceiling(levels / 2))} columns (or
#' \code{embed_dim}). Levels not seen in training, and \code{NA}, map to an
#' "unknown" row; prediction warns once when it meets unseen levels. With
#' factor features the default network is a functional model, and an autograd
#' \code{model_fn} is refused.
#'
#' @section Weight type for prediction:
#' \code{weight_type} (\code{"f32"}, \code{"f16"}, \code{"q8_0"}, \code{"q4_0"})
#' stores the dense weights of the trained network in that type for prediction
#' (\code{\link{ggml_quantize_model}}); training stays f32. It pays off on
#' wide networks. An autograd \code{model_fn} refuses anything but \code{"f32"}.
#' Layers whose input size is not a multiple of 32 stay f32; that is reported
#' once per R session (per process under parallel workers), see the
#' \code{ggmlr_quant_fallback} warning class in \code{\link{ggml_quantize_model}}.
#'
#' @section The \code{model_fn} field:
#' A function with signature
#' \preformatted{function(task, n_features, n_out, pars) -> ggml_sequential_model}
#' where \code{task} is the training \code{\link[mlr3:TaskClassif]{TaskClassif}},
#' \code{n_features} is the number of input columns (numeric features, then
#' one level-code column per factor feature; the layout is in
#' \code{pars$tab_factors}, \code{NULL} without factors), \code{n_out} is the
#' number of classes, and \code{pars} is a named list of the learner's current
#' parameter values. The function must return an \strong{uncompiled} sequential
#' model; the learner will call \code{\link{ggml_compile}} with the correct
#' loss (\code{"categorical_crossentropy"}).
#'
#' The \code{model_fn} is stored outside the ParamSet (R6/paradox do not
#' serialize functions), so set it via \code{learner$model_fn <- ...} after
#' construction.
#'
#' @section Parameters:
#' \describe{
#'   \item{\code{epochs}}{Integer, \eqn{\ge 1}. Number of training epochs. Default 10.}
#'   \item{\code{batch_size}}{Integer, \eqn{\ge 1}. Minibatch size. Default 32.}
#'   \item{\code{optimizer}}{Character, one of \code{"adam"}, \code{"sgd"}. Default \code{"adam"}.}
#'   \item{\code{validation_split}}{Numeric in \eqn{[0, 1)}. Default 0.}
#'   \item{\code{verbose}}{Integer in \eqn{\{0, 1, 2\}}. Default 0 (silent).}
#'   \item{\code{backend}}{Character, one of \code{"auto"}, \code{"cpu"}, \code{"gpu"}. Default \code{"auto"}.}
#'   \item{\code{hidden_layers}}{Integer vector. Widths of hidden layers used by
#'     the default \code{model_fn}. Default \code{c(128, 64)}. Ignored if
#'     \code{model_fn} is user-supplied and does not read it.}
#'   \item{\code{activation}}{Character. Hidden-layer activation for the default
#'     \code{model_fn}. Default \code{"relu"}.}
#'   \item{\code{dropout}}{Numeric in \eqn{[0, 1)}. Dropout rate for the default
#'     \code{model_fn}. Default \code{0.2}.}
#'   \item{\code{callbacks}}{List of ggmlR callbacks (e.g.
#'     \code{ggml_callback_early_stopping()}) passed through to
#'     \code{\link{ggml_fit}}. Default empty list. Honoured by sequential and
#'     functional models (not by an autograd \code{model_fn}). Callback state
#'     such as early-stopping patience resets at the start of every fit, so one
#'     object can be shared across resampling folds.}
#' }
#'
#' @section Observation weights:
#' This learner honours the \code{"weights"} property: if the task carries a
#' \code{weights_learner} column (or legacy \code{weights}), it is passed to
#' \code{\link{ggml_fit}} as \code{sample_weight}. The weights must be a
#' numeric vector of length equal to the number of training rows; missing
#' weights for any row cause an error. Row alignment follows
#' \code{task$row_ids}, so arbitrary internal ordering inside the task is
#' handled correctly. Weights are only applied by the sequential/functional
#' tradepath; an autograd \code{model_fn} (returning an \code{ag_sequential})
#' does not apply them and the learner warns when weights are present.
#'
#' @section Predict types:
#' Supports \code{"response"} and \code{"prob"}. The underlying softmax output
#' is always computed; \code{response} is the argmax class.
#'
#' @examples
#' \dontrun{
#' if (requireNamespace("mlr3", quietly = TRUE)) {
#'   library(mlr3)
#'   task <- tsk("iris")
#'
#'   learner <- LearnerClassifGGML$new()
#'   learner$predict_type <- "prob"
#'   learner$param_set$values$epochs <- 20
#'   learner$param_set$values$batch_size <- 16
#'
#'   learner$train(task)
#'   pred <- learner$predict(task)
#'   pred$score(msr("classif.acc"))
#' }
#' }
#'
#' @noRd
.make_LearnerClassifGGML <- function() R6::R6Class(
  "LearnerClassifGGML",
  inherit = mlr3::LearnerClassif,
  public = list(

    #' @field training_fn Optional user-supplied training loop for the
    #'   autograd tradepath. Only consulted when \code{model_fn} returns an
    #'   \code{ag_sequential} module. Signature
    #'   \code{function(model, x, y, pars) -> trained model}, where \code{x} is
    #'   the feature matrix \code{[rows, features]}, \code{y} is the one-hot
    #'   label matrix \code{[rows, classes]}, and \code{pars} is the learner's
    #'   current parameter list. If \code{NULL} (default), a built-in Adam/SGD
    #'   loop with fused softmax cross-entropy is used. The autograd model must
    #'   output raw logits (no terminal softmax). Sequential and functional
    #'   models ignore this field.
    training_fn = NULL,

    #' @field model_fn Optional user-supplied model builder. See the
    #'   \dQuote{The \code{model_fn} field} section above. If \code{NULL}
    #'   (default), \code{\link{ggml_default_mlp}} is used.
    model_fn = NULL,

    #' @description Marshal \code{self$model} in place for transport to
    #'   parallel workers.
    #' @param ... Additional arguments forwarded to
    #'   \code{\link[mlr3]{marshal_model}}.
    marshal = function(...) {
      self$model <- mlr3::marshal_model(self$model, inplace = TRUE, ...)
      invisible(self)
    },

    #' @description Embeddings: the output of one layer of the trained network
    #'   for every row of \code{task} (see \code{\link{ggml_embed}}). Data are
    #'   encoded as for prediction, so unseen factor levels map to the unknown
    #'   row, with a warning.
    #' @param task An mlr3 task with the training features.
    #' @param layer Layer name (as in \code{tidy()}) or row number; \code{NULL}
    #'   (default) = the last hidden layer.
    #' @return A numeric matrix, rows = task rows, columns \code{emb_1}, ...
    embed = function(task, layer = NULL) {
      if (is.null(self$model))
        stop("the learner has not been trained", call. = FALSE)
      if (isTRUE(self$marshaled))
        stop("the model is marshaled; call $unmarshal() first", call. = FALSE)
      .ggmlr_tab_embed(self$model, task$data(cols = task$feature_names),
                       layer = layer)
    },

    #' @description Reverse a prior call to \code{$marshal()}.
    #' @param ... Additional arguments forwarded to
    #'   \code{\link[mlr3]{unmarshal_model}}.
    unmarshal = function(...) {
      self$model <- mlr3::unmarshal_model(self$model, inplace = TRUE, ...)
      invisible(self)
    },

    #' @description Create a new \code{LearnerClassifGGML}.
    initialize = function() {
      ps <- paradox::ps(
        epochs           = paradox::p_int(lower = 1L, default = 10L, tags = "train"),
        batch_size       = paradox::p_int(lower = 1L, default = 32L, tags = "train"),
        optimizer        = paradox::p_fct(levels = c("adam", "sgd"),
                                          default = "adam", tags = "train"),
        validation_split = paradox::p_dbl(lower = 0, upper = 1 - 1e-8,
                                          default = 0, tags = "train"),
        verbose          = paradox::p_int(lower = 0L, upper = 2L,
                                          default = 0L, tags = "train"),
        backend          = paradox::p_fct(levels = c("auto", "cpu", "gpu"),
                                          default = "auto", tags = "train"),
        hidden_layers    = paradox::p_uty(default = c(128L, 64L), tags = "train"),
        activation       = paradox::p_uty(default = "relu", tags = "train"),
        dropout          = paradox::p_dbl(lower = 0, upper = 1 - 1e-8,
                                          default = 0.2, tags = "train"),
        callbacks        = paradox::p_uty(default = list(), tags = "train"),
        # learning_rate applies to every model (the shared core sets it at the
        # start of ggml_fit). max_grad_norm clips by global norm on every path
        # (inside ggml-opt for sequential/functional models).
        learning_rate    = paradox::p_dbl(lower = 0, default = 1e-3,
                                          tags = "train"),
        max_grad_norm    = paradox::p_dbl(lower = 0, default = Inf,
                                          tags = "train"),
        # Architecture as tunable numbers: n_layers hidden layers of `units`
        # each; an explicitly set hidden_layers wins (default c(128, 64)).
        n_layers         = paradox::p_int(lower = 0L, tags = "train"),
        units            = paradox::p_int(lower = 1L, default = 64L, tags = "train"),
        weight_decay     = paradox::p_dbl(lower = 0, upper = 1, default = 0,
                                          tags = "train"),
        # Early stopping after `patience` epochs without improvement of
        # val_loss (train_loss without a validation split). Unset = off.
        patience         = paradox::p_int(lower = 1L, tags = "train"),
        # Learning-rate schedule and its parameters (dials names).
        lr_schedule      = paradox::p_fct(levels = c("none", "step", "decay_time",
                                                     "decay_expo", "cyclic",
                                                     "cosine", "plateau"),
                                          default = "none", tags = "train"),
        rate_decay       = paradox::p_dbl(lower = 0, default = 1, tags = "train"),
        rate_reduction   = paradox::p_dbl(lower = 0, upper = 1, default = 0.5,
                                          tags = "train"),
        rate_steps       = paradox::p_int(lower = 1L, default = 5L, tags = "train"),
        rate_largest     = paradox::p_dbl(lower = 0, default = 0.1, tags = "train"),
        rate_step_size   = paradox::p_int(lower = 1L, default = 5L, tags = "train"),
        # Reproducibility: fixes weight init, dropout masks and shuffling.
        # Unset = non-deterministic. See ggml_set_seed().
        seed             = paradox::p_int(tags = "train"),
        # Factor features: embedding size min(embed_dim_max, ceiling(levels / 2)),
        # or embed_dim (one number, or a vector named by feature) when set.
        embed_dim_max    = paradox::p_int(lower = 1L, default = 50L, tags = "train"),
        embed_dim        = paradox::p_uty(tags = "train"),
        # Dense weight type for prediction (ggml_quantize_model()); training
        # stays f32. Not for tuning: it does not change the fit.
        weight_type      = paradox::p_fct(c("f32", "f16", "q8_0", "q4_0"),
                                          default = "f32", tags = "train")
      )

      ps$values <- list(
        epochs           = 10L,
        batch_size       = 32L,
        optimizer        = "adam",
        validation_split = 0,
        verbose          = 0L,
        backend          = "auto",
        activation       = "relu",
        dropout          = 0.2,
        callbacks        = list(),
        learning_rate    = 1e-3,
        max_grad_norm    = Inf
      )

      super$initialize(
        id             = "classif.ggml",
        param_set      = ps,
        predict_types  = c("response", "prob"),
        feature_types  = c("numeric", "integer", "logical", "factor", "ordered",
                           "character"),
        properties     = c("multiclass", "twoclass", "marshal", "weights"),
        packages       = c("mlr3", "ggmlR"),
        label          = "ggmlR Neural Network",
        man            = "ggmlR::LearnerClassifGGML"
      )
    }
  ),

  private = list(
    # Read observation weights from a task, handling both current
    # (`weights_learner`) and legacy (`weights`) mlr3 API. Returns a numeric
    # vector aligned to the row order produced by `task$data()` (which follows
    # `task$row_ids`), or NULL if the task carries no weights.
    .extract_weights = function(task) {
      # mlr3 >= 1.0 decides via use_weights ("use" / "ignore") whether weights
      # apply; .get_weights() returns them in weights_learner order, so the
      # alignment to task$row_ids below is still needed.
      if (is.function(private$.get_weights) &&
          is.null(private$.get_weights(task))) return(NULL)
      wdt <- tryCatch(task$weights_learner, error = function(e) NULL)
      if (is.null(wdt) || nrow(wdt) == 0L) return(NULL)
      w <- wdt$weight[match(task$row_ids, wdt$row_id)]
      if (anyNA(w)) {
        stop("LearnerClassifGGML: task weights are missing for ",
             sum(is.na(w)), " of ", length(w), " training rows.",
             call. = FALSE)
      }
      as.double(w)
    },

    # Default autograd training loop (classification). Activated when
    # `model_fn` returns an ag_sequential module. `x` is [rows, features] and
    # `y` is the one-hot label matrix [rows, classes]; autograd modules expect
    # [features, batch] / [classes, batch], so both are transposed. The model
    # must output raw logits; fused softmax cross-entropy is applied here.
    # Returns the trained (in-place updated) ag_sequential module.
    .train_autograd = function(model, x, y, pars) {
      .ggmlr_tab_train_autograd(model, x, y, pars, mode = "classification",
                                label = "classif.ggml")
    },

    # The pipeline lives in .ggmlr_tab_fit() (R/tabular_core.R), shared with
    # the regression learner and the parsnip engines.
    .train = function(task) {
      pars <- self$param_set$get_values(tags = "train")
      out <- .ggmlr_tab_fit(
        task$data(cols = task$feature_names), task$truth(),
        mode        = "classification",
        spec        = pars,
        weights     = private$.extract_weights(task),
        model_fn    = self$model_fn,
        task        = task,
        training_fn = self$training_fn %||% private$.train_autograd,
        class_names = task$class_names,
        label       = "LearnerClassifGGML")
      class(out) <- c("classif_ggml_model", "ggmlr_tab_model", "list")
      out
    },

    .predict = function(task) {
      prob <- .ggmlr_tab_predict(self$model, task$data(cols = task$feature_names))
      out <- list()
      if ("prob" %in% self$predict_type) {
        out$prob <- prob
      }
      if ("response" %in% self$predict_type) {
        idx <- max.col(prob, ties.method = "first")
        out$response <- factor(self$model$class_names[idx],
                               levels = self$model$class_names)
      }
      out
    }
  ),

  active = list(
    #' @field marshaled Logical, read-only. \code{TRUE} if \code{self$model}
    #'   has been marshaled and not yet unmarshaled.
    marshaled = function(rhs) {
      if (!missing(rhs)) stop("`marshaled` is read-only.", call. = FALSE)
      mlr3::is_marshaled_model(self$model)
    }
  )
)
