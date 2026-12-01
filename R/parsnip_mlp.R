# ============================================================================
# tidymodels / parsnip integration
#
# Registers "ggml" as an engine for parsnip::mlp() in both classification
# and regression modes. All registration happens lazily from .onLoad()
# via make_mlp_ggml(), so parsnip remains in Suggests only.
#
# Interface: "data.frame" — parsnip passes the predictors as they are + y.
# Encoding:  predictor_indicators = "none" — factor / character predictors reach
#            the core and become entity embeddings (R/tabular_core.R).
# ============================================================================

# ── Registration function (called from .onLoad) ─────────────────────────────

make_mlp_ggml <- function() {

  # --- engine + dependency ------------------------------------------------
  parsnip::set_model_engine("mlp", mode = "classification", eng = "ggml")
  parsnip::set_model_engine("mlp", mode = "regression",     eng = "ggml")
  parsnip::set_dependency("mlp",   eng = "ggml", pkg = "ggmlR")

  # --- argument mapping ---------------------------------------------------
  # parsnip name    → ggmlR name
  # hidden_units is the width of each hidden layer (one layer unless the engine
  # argument n_layers says otherwise); a vector still gives the layers directly.
  parsnip::set_model_arg("mlp", "ggml", "hidden_units", "hidden_units",
                         has_submodel = FALSE,
                         func = list(pkg = "dials", fun = "hidden_units",
                                     range = c(8L, 256L)))
  parsnip::set_model_arg("mlp", "ggml", "penalty", "weight_decay",
                         has_submodel = FALSE,
                         func = list(pkg = "dials", fun = "penalty",
                                     range = c(-6, -1)))
  parsnip::set_model_arg("mlp", "ggml", "epochs", "epochs",
                         has_submodel = FALSE,
                         func = list(pkg = "dials", fun = "epochs"))
  parsnip::set_model_arg("mlp", "ggml", "dropout", "dropout",
                         has_submodel = FALSE,
                         func = list(pkg = "dials", fun = "dropout"))
  # Only activations that nn_apply_activation() knows AND that train (have a
  # backward): dials::activation() alone offers 23 values, most of which would
  # stop tune_grid() with "Unknown activation". hardsigmoid/hardswish have a
  # backward since 2026-11 (ggml-graph.c); "linear" is not implemented. Same
  # idea as brulee's registration.
  parsnip::set_model_arg("mlp", "ggml", "activation", "activation",
                         has_submodel = FALSE,
                         func = list(pkg = "dials", fun = "activation",
                                     values = c("relu", "sigmoid", "tanh",
                                                "silu", "gelu", "hardsigmoid",
                                                "hardswish")))
  parsnip::set_model_arg("mlp", "ggml", "learn_rate", "learn_rate",
                         has_submodel = FALSE,
                         func = list(pkg = "dials", fun = "learn_rate",
                                     range = c(-4, -1)))

  # Engine arguments, tunable through set_engine("ggml", x = tune()). Names and
  # dials objects follow the brulee engine, so tune_grid()/grid_*() know them;
  # only n_layers has a ggmlR dials object (ggml_n_layers()).
  eng_args <- list(
    list("batch_size",     "batch_size",     list(pkg = "dials", fun = "batch_size")),
    list("stop_iter",      "stop_iter",      list(pkg = "dials", fun = "stop_iter")),
    list("rate_schedule",  "rate_schedule",  list(pkg = "dials", fun = "rate_schedule",
                                                  values = .ggmlr_tab_schedules)),
    list("rate_decay",     "rate_decay",     list(pkg = "dials", fun = "rate_decay")),
    list("rate_reduction", "rate_reduction", list(pkg = "dials", fun = "rate_reduction")),
    list("rate_steps",     "rate_steps",     list(pkg = "dials", fun = "rate_steps")),
    list("rate_largest",   "rate_largest",   list(pkg = "dials", fun = "rate_largest")),
    list("rate_step_size", "rate_step_size", list(pkg = "dials", fun = "rate_step_size")),
    list("n_layers",       "n_layers",       list(pkg = "ggmlR", fun = "ggml_n_layers")),
    list("embed_dim_max",  "embed_dim_max",  list(pkg = "ggmlR", fun = "ggml_embed_dim_max"))
  )
  # parsnip < 1.5.0 protects every registered argument name, so translate()
  # silently drops these from set_engine(). There, leave them unregistered:
  # they still reach the fit function, they just are not tunable.
  if (utils::packageVersion("parsnip") >= "1.5.0") {
    for (a in eng_args) {
      parsnip::set_model_arg("mlp", "ggml", a[[1]], a[[2]], has_submodel = FALSE,
                             func = a[[3]])
    }
  }

  # --- fit ----------------------------------------------------------------
  parsnip::set_fit(
    model = "mlp",
    eng   = "ggml",
    mode  = "classification",
    value = list(
      interface = "data.frame",
      protect   = c("x", "y"),
      func      = c(pkg = "ggmlR", fun = "ggmlr_parsnip_fit_classif"),
      defaults  = list()
    )
  )

  parsnip::set_fit(
    model = "mlp",
    eng   = "ggml",
    mode  = "regression",
    value = list(
      interface = "data.frame",
      protect   = c("x", "y"),
      func      = c(pkg = "ggmlR", fun = "ggmlr_parsnip_fit_regr"),
      defaults  = list()
    )
  )

  # --- encoding -----------------------------------------------------------
  parsnip::set_encoding(
    model                = "mlp",
    eng                  = "ggml",
    mode                 = "classification",
    options              = list(
      predictor_indicators = "none",
      compute_intercept    = FALSE,
      # Drop the formula-supplied "(Intercept)" column before it reaches the
      # engine fit. parsnip 1.5+ adds it during formula processing even when
      # compute_intercept = FALSE; without removal it inflates ncol(x) (e.g.
      # iris 4 -> 5) and leaks into the predict path.
      remove_intercept     = TRUE,
      allow_sparse_x       = FALSE
    )
  )

  parsnip::set_encoding(
    model                = "mlp",
    eng                  = "ggml",
    mode                 = "regression",
    options              = list(
      predictor_indicators = "none",
      compute_intercept    = FALSE,
      remove_intercept     = TRUE,
      allow_sparse_x       = FALSE
    )
  )

  # --- predict: classification --------------------------------------------
  parsnip::set_pred(
    model = "mlp",
    eng   = "ggml",
    mode  = "classification",
    type  = "class",
    value = list(
      pre  = NULL,
      post = NULL,
      func = c(fun = "predict"),
      args = list(
        object   = rlang::expr(object$fit),
        new_data = rlang::expr(new_data),
        type     = "class"
      )
    )
  )

  parsnip::set_pred(
    model = "mlp",
    eng   = "ggml",
    mode  = "classification",
    type  = "prob",
    value = list(
      pre  = NULL,
      post = NULL,
      func = c(fun = "predict"),
      args = list(
        object   = rlang::expr(object$fit),
        new_data = rlang::expr(new_data),
        type     = "prob"
      )
    )
  )

  # --- predict: raw = layer embeddings (ggml_embed()) ----------------------
  # predict(fit, new_data, type = "raw", opts = list(layer = "dense_1")):
  # parsnip appends opts to these args. Default layer: the last hidden layer.
  for (md in c("classification", "regression")) {
    parsnip::set_pred(
      model = "mlp",
      eng   = "ggml",
      mode  = md,
      type  = "raw",
      value = list(
        pre  = NULL,
        post = NULL,
        func = c(fun = "predict"),
        args = list(
          object   = rlang::expr(object$fit),
          new_data = rlang::expr(new_data),
          type     = "raw"
        )
      )
    )
  }

  # --- predict: regression ------------------------------------------------
  parsnip::set_pred(
    model = "mlp",
    eng   = "ggml",
    mode  = "regression",
    type  = "numeric",
    value = list(
      pre  = NULL,
      post = NULL,
      func = c(fun = "predict"),
      args = list(
        object   = rlang::expr(object$fit),
        new_data = rlang::expr(new_data),
        type     = "numeric"
      )
    )
  )
}

# ── Internal helpers ────────────────────────────────────────────────────────

# ── Fit wrappers (called by parsnip) ────────────────────────────────────────
# Thin: the pipeline lives in .ggmlr_tab_fit() (R/tabular_core.R), shared with
# the mlr3 learners. The learning rate is applied there.

#' parsnip ggml engine: classification fit
#'
#' Internal fit wrapper called by parsnip when `mlp()` is used with
#' `engine = "ggml"` in classification mode. Not intended for direct use.
#'
#' @param x Data frame of predictors: numeric, logical, factor or character
#'   (factor / character columns become entity embeddings).
#' @param y Factor of class labels.
#' @param hidden_units Width of each hidden layer (`mlp(hidden_units =)`); a
#'   vector gives the layer widths directly. With `n_layers`, that many layers
#'   of this width.
#' @param n_layers Number of hidden layers of `hidden_units` each (engine
#'   argument, tunable; dials object [ggml_n_layers()]).
#' @param hidden_layers Integer vector of hidden layer widths; wins over
#'   `hidden_units`/`n_layers`. Default (all three unset): `c(128, 64)`.
#' @param epochs Number of training epochs.
#' @param dropout Dropout rate in `[0, 1)`.
#' @param activation Hidden activation, e.g. `"relu"`.
#' @param learn_rate Optional learning rate.
#' @param batch_size Minibatch size.
#' @param verbose Verbosity level (0/1/2).
#' @param validation_split Fraction in `[0, 1)` for validation.
#' @param callbacks List of ggmlR callbacks.
#' @param optimizer One of `"adam"`, `"sgd"`.
#' @param backend One of `"auto"`, `"cpu"`, `"vulkan"`.
#' @param seed Optional integer RNG seed for reproducible weight init / training.
#' @param weight_decay Decoupled weight decay passed to [ggml_compile()]
#'   (0 = none; `mlp(penalty =)` and the `penalty` of the linear-model engines).
#' @param stop_iter Early stopping after this many epochs without improvement
#'   of the validation loss (training loss without a validation split); `NULL`
#'   = off. Same name as in brulee / dials.
#' @param rate_schedule Learning-rate schedule: `"none"`, `"step"`,
#'   `"decay_time"`, `"decay_expo"`, `"cyclic"` (the dials values) or
#'   `"cosine"`, `"plateau"`.
#' @param rate_decay,rate_reduction,rate_steps,rate_largest,rate_step_size
#'   Schedule parameters, named as in dials: `rate_decay` for the decay
#'   schedules, `rate_reduction`/`rate_steps` for step and plateau,
#'   `rate_largest`/`rate_step_size` for cyclic.
#' @param max_grad_norm Clip gradients by global norm ([ggml_compile()]);
#'   `Inf` = off.
#' @param embed_dim_max Largest embedding size of a factor / character
#'   predictor: each gets `min(embed_dim_max, ceiling(levels / 2))` columns
#'   (engine argument, tunable; dials object [ggml_embed_dim_max()]).
#' @param embed_dim Embedding size given directly: one number for all factor
#'   predictors, or a vector named by predictor; wins over `embed_dim_max`.
#' @param weight_type Weight type of the dense layers for prediction:
#'   `"f32"` (default), `"f16"`, `"q8_0"` or `"q4_0"`; training stays f32
#'   (see [ggml_quantize_model()]; the output layer stays f32). Pays off on wide
#'   networks; not tunable, compare the types on one fitted model instead.
#'   Layers whose input size is not a multiple of 32 stay f32; that is
#'   reported once per R session (per process under parallel workers), see
#'   the `ggmlr_quant_fallback` warning class in [ggml_quantize_model()].
#' @param ... Unused.
#' @return A fitted `ggmlr_parsnip_model` object.
#' @keywords internal
#' @export
ggmlr_parsnip_fit_classif <- function(x, y,
                                      hidden_units = NULL,
                                      n_layers = NULL,
                                      hidden_layers = NULL,
                                      epochs = 10L,
                                      dropout = 0.2,
                                      activation = "relu",
                                      learn_rate = NULL,
                                      batch_size = 32L,
                                      verbose = 0L,
                                      validation_split = 0.0,
                                      callbacks = list(),
                                      optimizer = "adam",
                                      backend = "auto",
                                      seed = NULL,
                                      weight_decay = 0,
                                      stop_iter = NULL,
                                      rate_schedule = "none",
                                      rate_decay = 1,
                                      rate_reduction = 0.5,
                                      rate_steps = 5L,
                                      rate_largest = 0.1,
                                      rate_step_size = 5L,
                                      max_grad_norm = Inf,
                                      embed_dim_max = 50L,
                                      embed_dim = NULL,
                                      weight_type = "f32",
                                      ...) {
  spec <- .ggmlr_parsnip_spec(environment())
  out <- .ggmlr_tab_fit(x, y, mode = "classification", spec = spec,
                        class_names = levels(y), label = "parsnip ggml")
  class(out) <- c("ggmlr_parsnip_model", class(out))
  out
}

#' parsnip ggml engine: regression fit
#'
#' Internal fit wrapper called by parsnip when `mlp()` is used with
#' `engine = "ggml"` in regression mode. Not intended for direct use.
#'
#' @inheritParams ggmlr_parsnip_fit_classif
#' @param y Numeric response vector.
#' @return A fitted `ggmlr_parsnip_model` object.
#' @keywords internal
#' @export
ggmlr_parsnip_fit_regr <- function(x, y,
                                   hidden_units = NULL,
                                   n_layers = NULL,
                                   hidden_layers = NULL,
                                   epochs = 10L,
                                   dropout = 0.2,
                                   activation = "relu",
                                   learn_rate = NULL,
                                   batch_size = 32L,
                                   verbose = 0L,
                                   validation_split = 0.0,
                                   callbacks = list(),
                                   optimizer = "adam",
                                   backend = "auto",
                                   seed = NULL,
                                   weight_decay = 0,
                                   stop_iter = NULL,
                                   rate_schedule = "none",
                                   rate_decay = 1,
                                   rate_reduction = 0.5,
                                   rate_steps = 5L,
                                   rate_largest = 0.1,
                                   rate_step_size = 5L,
                                   max_grad_norm = Inf,
                                   embed_dim_max = 50L,
                                   embed_dim = NULL,
                                   weight_type = "f32",
                                   ...) {
  spec <- .ggmlr_parsnip_spec(environment())
  out <- .ggmlr_tab_fit(x, y, mode = "regression", spec = spec,
                        label = "parsnip ggml")
  class(out) <- c("ggmlr_parsnip_model", class(out))
  out
}

# parsnip / dials argument names -> the core's spec. hidden_units is the layer
# width: a vector is taken as the layers themselves (as before), a single
# number is one layer unless n_layers asks for more.
.ggmlr_parsnip_spec <- function(e) {
  hidden_layers <- e$hidden_layers
  n_layers      <- e$n_layers
  units         <- NULL
  if (is.null(hidden_layers) && !is.null(e$hidden_units)) {
    if (length(e$hidden_units) > 1L) {
      hidden_layers <- e$hidden_units
    } else {
      units    <- e$hidden_units
      n_layers <- n_layers %||% 1L
    }
  }
  list(hidden_layers = hidden_layers, n_layers = n_layers, units = units,
       epochs = e$epochs, dropout = e$dropout, activation = e$activation,
       learning_rate = e$learn_rate, batch_size = e$batch_size,
       verbose = e$verbose, validation_split = e$validation_split,
       callbacks = e$callbacks, optimizer = e$optimizer, backend = e$backend,
       seed = e$seed, weight_decay = e$weight_decay,
       patience = e$stop_iter, lr_schedule = e$rate_schedule,
       rate_decay = e$rate_decay, rate_reduction = e$rate_reduction,
       rate_steps = e$rate_steps, rate_largest = e$rate_largest,
       rate_step_size = e$rate_step_size, max_grad_norm = e$max_grad_norm,
       embed_dim_max = e$embed_dim_max, embed_dim = e$embed_dim,
       weight_type = e$weight_type)
}

# ── Predict method ──────────────────────────────────────────────────────────

#' @keywords internal
#' @export
predict.ggmlr_parsnip_model <- function(object, new_data, type = "class",
                                        layer = NULL, ...) {
  # type = "raw": embeddings of one layer (ggml_embed()); parsnip passes
  # predict(..., type = "raw", opts = list(layer = ...)) through as `layer`.
  if (identical(type, "raw"))
    return(.ggmlr_tab_embed(object, new_data, layer = layer))

  # .ggmlr_tab_predict keeps only the predictor columns seen at fit time:
  # augment() passes the full data frame (predictors + outcome), and the
  # outcome is often a factor. feature_names may be NULL for models fitted
  # before it was recorded -- then all columns are used, as before.
  raw <- .ggmlr_tab_predict(object, new_data)

  if (identical(object[["mode"]], "classification")) {
    if (type == "prob") {
      out <- as.data.frame(raw)
      names(out) <- paste0(".pred_", object$class_names)
      tibble::as_tibble(out)
    } else {
      idx <- max.col(raw, ties.method = "first")
      tibble::tibble(.pred_class = factor(object$class_names[idx],
                                          levels = object$class_names))
    }
  } else {
    tibble::tibble(.pred = raw)
  }
}

#' Number of Hidden Layers (dials parameter)
#'
#' A \pkg{dials} parameter for the \code{n_layers} engine argument of the
#' \code{"ggml"} engine of \code{parsnip::mlp()}: that many hidden layers, each
#' \code{hidden_units} wide. 0 layers is a linear (or logistic / multinomial)
#' model.
#'
#' @param range Two integers, the smallest and largest number of layers.
#' @param trans A transformation object, or \code{NULL} for none.
#' @return A \code{dials} quantitative parameter.
#' @export
#' @examples
#' \donttest{
#' if (requireNamespace("dials", quietly = TRUE)) ggml_n_layers()
#' }
ggml_n_layers <- function(range = c(1L, 4L), trans = NULL) {
  if (!requireNamespace("dials", quietly = TRUE))
    stop("ggml_n_layers() needs the 'dials' package.", call. = FALSE)
  dials::new_quant_param(
    type      = "integer",
    range     = range,
    inclusive = c(TRUE, TRUE),
    trans     = trans,
    label     = c(n_layers = "# Hidden Layers"),
    finalize  = NULL
  )
}

#' Largest Factor Embedding Size (dials parameter)
#'
#' A \pkg{dials} parameter for the \code{embed_dim_max} engine argument of the
#' \code{"ggml"} engine of \code{parsnip::mlp()}: each factor (or character)
#' predictor is embedded in \code{min(embed_dim_max, ceiling(levels / 2))}
#' columns.
#'
#' @param range Two integers, the smallest and largest embedding size.
#' @param trans A transformation object, or \code{NULL} for none.
#' @return A \code{dials} quantitative parameter.
#' @export
#' @examples
#' \donttest{
#' if (requireNamespace("dials", quietly = TRUE)) ggml_embed_dim_max()
#' }
ggml_embed_dim_max <- function(range = c(2L, 50L), trans = NULL) {
  if (!requireNamespace("dials", quietly = TRUE))
    stop("ggml_embed_dim_max() needs the 'dials' package.", call. = FALSE)
  dials::new_quant_param(
    type      = "integer",
    range     = range,
    inclusive = c(TRUE, TRUE),
    trans     = trans,
    label     = c(embed_dim_max = "Largest Embedding Size"),
    finalize  = NULL
  )
}
