# Shared core of the tabular integrations: the parsnip "ggml" engines
# (R/parsnip_mlp.R, R/parsnip_linear.R) and the mlr3 learners
# (R/LearnerClassifGGML.R, R/LearnerRegrGGML.R).
#
# Before this, each of the four fit paths repeated the same pipeline
# (data -> matrix -> one-hot -> default MLP -> compile -> fit -> predict) and
# they had drifted apart: the mlr3 learners accepted learning_rate and
# max_grad_norm but ignored both on the ggml path, parsnip had weight_decay but
# no observation weights, only mlr3 had model_fn. One implementation here, thin
# wrappers there; every later extension (tuning, factor embeddings, embedding
# extraction, quantization) lands once.
#
# Internal: not exported. The wrappers keep their own result classes and fields
# (ggmlr_parsnip_model, classif_ggml_model / regr_ggml_model), on which broom,
# marshal, diagnostics and saved objects depend; the core only adds the common
# class "ggmlr_tab_model".

# Hyperparameters every tabular fit understands. NULL means "not set" (for
# learning_rate: keep ggml's own default, 1e-3 for adam and sgd alike).
.ggmlr_tab_defaults <- list(
  # Architecture. An explicit hidden_layers vector wins; otherwise n_layers
  # layers of `units` each (both tunable numbers); with neither, c(128, 64).
  hidden_layers    = NULL,
  n_layers         = NULL,
  units            = 64L,
  activation       = "relu",
  dropout          = 0.2,
  epochs           = 10L,
  batch_size       = 32L,
  optimizer        = "adam",
  learning_rate    = NULL,
  weight_decay     = 0,
  max_grad_norm    = Inf,
  validation_split = 0,
  verbose          = 0L,
  callbacks        = list(),
  backend          = "auto",
  seed             = NULL,
  # Learning-rate schedule: the dials::rate_schedule() values (none, step,
  # decay_time, decay_expo, cyclic) plus cosine and plateau. Their parameters
  # carry the dials names. step / plateau: x rate_reduction every rate_steps
  # epochs (plateau: rate_steps epochs without improvement).
  lr_schedule      = "none",
  rate_decay       = 1,
  rate_reduction   = 0.5,
  rate_steps       = 5L,
  rate_largest     = 0.1,
  rate_step_size   = 5L,
  # Early stopping after `patience` epochs without improvement of val_loss
  # (train_loss when there is no validation split); NULL = off.
  patience         = NULL,
  # Factor (and character) predictors go through entity embeddings: one table
  # per factor of min(embed_dim_max, ceiling(levels / 2)) columns, unless
  # embed_dim gives the size (one number for all, or a vector named by factor).
  embed_dim_max    = 50L,
  embed_dim        = NULL,
  # Weight type of the dense layers for prediction (ggml_quantize_model());
  # training stays f32. Applied once, after ggml_fit, in .ggmlr_tab_fit.
  weight_type      = "f32"
)

.ggmlr_tab_schedules <- c("none", "step", "decay_time", "decay_expo", "cyclic",
                          "cosine", "plateau")

#' Fill a tabular spec with defaults
#'
#' Entries that are absent or NULL take the default; anything else the caller
#' put in (an mlr3 learner passes its whole parameter list) is kept, so a
#' user-supplied model_fn / training_fn still sees it.
#' @noRd
.ggmlr_tab_spec <- function(spec = list()) {
  for (nm in names(.ggmlr_tab_defaults)) {
    if (is.null(spec[[nm]]) && !is.null(.ggmlr_tab_defaults[[nm]]))
      spec[[nm]] <- .ggmlr_tab_defaults[[nm]]
  }
  if (identical(spec$backend, "gpu")) spec$backend <- "vulkan"
  if (is.null(spec$hidden_layers)) {
    spec$hidden_layers <- if (!is.null(spec$n_layers)) {
      nl <- as.integer(spec$n_layers)
      if (length(nl) != 1L || is.na(nl) || nl < 0L)
        stop("'n_layers' must be one non-negative integer", call. = FALSE)
      un <- as.integer(spec$units)
      if (length(un) != 1L || is.na(un) || un < 1L)
        stop("'units' must be one positive integer", call. = FALSE)
      rep(un, nl)
    } else c(128L, 64L)
  }
  spec$hidden_layers <- as.integer(spec$hidden_layers)
  if (!spec$lr_schedule %in% .ggmlr_tab_schedules)
    stop("'lr_schedule' must be one of ", paste(.ggmlr_tab_schedules, collapse = ", "),
         call. = FALSE)
  if (!is.null(spec$patience)) {
    p <- as.integer(spec$patience)
    if (length(p) != 1L || is.na(p) || p < 1L)
      stop("'patience' must be NULL or one positive integer", call. = FALSE)
    spec$patience <- p
  }
  em <- as.integer(spec$embed_dim_max)
  if (length(em) != 1L || is.na(em) || em < 1L)
    stop("'embed_dim_max' must be one positive integer", call. = FALSE)
  spec$embed_dim_max <- em
  spec$weight_type   <- nn_check_weight_type(spec$weight_type, "weight_type")
  spec$epochs        <- as.integer(spec$epochs)
  spec$batch_size    <- as.integer(spec$batch_size)
  spec$verbose       <- as.integer(spec$verbose)
  spec
}

.ggmlr_tab_is_factor <- function(col) is.factor(col) || is.character(col)

#' Factor layout of the training predictors
#'
#' @return NULL when there is no factor / character column; otherwise a list:
#'   num (numeric column names), fac (factor column names), levels (named list),
#'   cards (table rows per factor: levels + 1, row 0 = unknown / NA) and dims
#'   (embedding size per factor), both named by factor.
#' @noRd
.ggmlr_tab_factor_info <- function(x, spec) {
  if (!is.data.frame(x)) return(NULL)
  is_fac <- vapply(x, .ggmlr_tab_is_factor, logical(1))
  if (!any(is_fac)) return(NULL)
  fac <- names(x)[is_fac]
  # Only levels that occur in the training rows get a table row. A declared but
  # empty level (an unused factor level, the "new" level of recipes::step_novel())
  # would get a row no gradient ever reaches, i.e. its random init; it maps to
  # code 0 (unknown, zero-initialised) instead, like a level never seen.
  lev <- lapply(x[fac], function(col)
    if (is.factor(col)) levels(droplevels(col)) else sort(unique(col[!is.na(col)])))
  n_lev <- lengths(lev)
  if (any(n_lev < 1L))
    stop("factor predictor(s) ", paste(fac[n_lev < 1L], collapse = ", "),
         " have no levels with training rows", call. = FALSE)
  dims <- stats::setNames(pmin(spec[["embed_dim_max"]], ceiling(n_lev / 2)), fac)
  ed <- spec[["embed_dim"]]   # [[ ]]: spec$embed_dim partially matches embed_dim_max
  if (!is.null(ed)) {
    if (!is.numeric(ed) || anyNA(ed) || any(ed < 1))
      stop("'embed_dim' must hold positive integers", call. = FALSE)
    if (is.null(names(ed))) {
      if (length(ed) != 1L)
        stop("an unnamed 'embed_dim' must be one number", call. = FALSE)
      dims[] <- ed
    } else {
      unknown <- setdiff(names(ed), fac)
      if (length(unknown))
        stop("'embed_dim' names a column that is not a factor predictor: ",
             paste(unknown, collapse = ", "), call. = FALSE)
      dims[names(ed)] <- ed
    }
  }
  list(num = names(x)[!is_fac], fac = fac, levels = lev,
       cards = stats::setNames(as.integer(n_lev + 1L), fac),
       dims  = stats::setNames(as.integer(dims), fac))
}

#' Predictors as a double matrix, in the column order of feature_names
#'
#' With a factor layout (from .ggmlr_tab_factor_info) the numeric columns come
#' first, then one level-code column per factor: 1..L for the training levels,
#' 0 for NA and for levels not seen in training (one warning per call). This is
#' the input the "tab_features" node expects.
#' @noRd
.ggmlr_tab_x <- function(x, feature_names = NULL, factors = NULL) {
  if (is.data.frame(x)) {
    if (!is.null(feature_names)) {
      missing_cols <- setdiff(feature_names, names(x))
      if (length(missing_cols))
        stop("new data is missing predictor column(s): ",
             paste(missing_cols, collapse = ", "), call. = FALSE)
      x <- x[, feature_names, drop = FALSE]
    }
    if (!is.null(factors)) {
      unseen <- character(0)
      codes <- vapply(factors$fac, function(nm) {
        col  <- as.character(x[[nm]])
        code <- match(col, factors$levels[[nm]])
        bad  <- is.na(code) & !is.na(col)
        if (any(bad)) unseen <<- c(unseen, sprintf("%s (%d)", nm, sum(bad)))
        code[is.na(code)] <- 0L
        as.double(code)
      }, numeric(nrow(x)))
      if (length(unseen))
        warning("levels not seen in training were treated as unknown: ",
                paste(unseen, collapse = ", "), call. = FALSE)
      x <- x[, factors$num, drop = FALSE]
      if (nrow(x) == 1L) codes <- matrix(codes, nrow = 1L)
      colnames(codes) <- factors$fac
    }
    bad <- names(x)[!vapply(x, function(col)
      is.numeric(col) || is.logical(col), logical(1))]
    if (length(bad))
      stop("predictor column(s) ", paste(bad, collapse = ", "), " are not ",
           "numeric, logical, factor or character", call. = FALSE)
  }
  x <- as.matrix(x)
  storage.mode(x) <- "double"
  if (!is.null(factors)) x <- cbind(x, codes)
  x
}

#' Default MLP over numeric columns + factor embeddings (functional model)
#'
#' Same layers as ggml_default_mlp(), with the "tab_features" node in front.
#' @noRd
.ggmlr_tab_mlp <- function(factors, n_out, mode, hidden_layers, activation,
                           dropout) {
  inp <- ggml_input(shape = length(factors$num) + length(factors$fac))
  h <- .ggmlr_tab_features(inp, n_num = length(factors$num),
                           cards = factors$cards, dims = factors$dims)
  for (units in hidden_layers) {
    h <- ggml_layer_dense(h, units = units, activation = activation)
    if (dropout > 0) h <- ggml_layer_dropout(h, rate = dropout)
  }
  out <- ggml_layer_dense(h, units = n_out,
                          activation = if (mode == "classification") "softmax")
  ggml_model(inp, out)
}

#' Outcome as the label matrix ggml_fit() wants
#' @return list(y = matrix, class_names = character or NULL)
#' @noRd
.ggmlr_tab_y <- function(y, mode, class_names = NULL) {
  if (mode == "classification") {
    if (is.null(class_names)) class_names <- levels(as.factor(y))
    idx <- match(as.character(y), class_names)
    if (anyNA(idx))
      stop("outcome has values that are not among the classes: ",
           paste(unique(as.character(y)[is.na(idx)]), collapse = ", "),
           call. = FALSE)
    ym <- matrix(0, nrow = length(idx), ncol = length(class_names))
    ym[cbind(seq_along(idx), idx)] <- 1
    list(y = ym, class_names = class_names)
  } else {
    list(y = matrix(as.double(y), ncol = 1L), class_names = NULL)
  }
}

# Sets the learning rate at the start of training. It goes FIRST in the
# callback list, so a user's learning-rate schedule (which also acts at epoch 1)
# still has the last word.
# Both optimizer slots get the rate (only the active one is used), so the LR
# schedulers -- which read the adamw slot -- see it with sgd as well.
.ggmlr_tab_lr_callback <- function(lr, optimizer = "adam") {
  list(
    on_epoch_begin = function(epoch, logs, state) {
      if (epoch == 1L) .ggml_sched_set_lr(state, lr)
      invisible(NULL)
    }
  )
}

# The callbacks a spec asks for: LR schedule and early stopping. Both watch
# val_loss when there is a validation split, train_loss otherwise.
.ggmlr_tab_spec_callbacks <- function(spec) {
  monitor <- if (spec$validation_split > 0) "val_loss" else "train_loss"
  sched <- switch(spec$lr_schedule,
    none       = NULL,
    step       = ggml_schedule_step_decay(step_size = spec$rate_steps,
                                          gamma = spec$rate_reduction),
    decay_time = ggml_schedule_decay_time(decay = spec$rate_decay),
    decay_expo = ggml_schedule_decay_expo(decay = spec$rate_decay),
    cyclic     = ggml_schedule_cyclic(largest = spec$rate_largest,
                                      step_size = spec$rate_step_size),
    cosine     = ggml_schedule_cosine_decay(),
    plateau    = ggml_schedule_reduce_on_plateau(monitor = monitor,
                                                 factor = spec$rate_reduction,
                                                 patience = spec$rate_steps))
  stop_cb <- if (!is.null(spec$patience))
    ggml_callback_early_stopping(monitor = monitor, patience = spec$patience)
  Filter(Negate(is.null), list(sched, stop_cb))
}

#' R-level autograd training loop for an ag_sequential model_fn
#'
#' x is [rows, features], y the label matrix [rows, outputs]; ag modules work on
#' [features, batch], hence the transposes. Classification expects raw logits
#' and applies fused softmax cross-entropy; regression uses MSE.
#' @noRd
.ggmlr_tab_train_autograd <- function(model, x, y, pars, mode = "classification",
                                      label = "ggml") {
  xt <- t(x)
  yt <- t(y)
  n  <- ncol(xt)
  bs <- min(pars$batch_size, n)
  lr <- pars$learning_rate %||% 1e-3

  params <- model$parameters()
  opt <- if (identical(pars$optimizer, "sgd")) optimizer_sgd(params, lr = lr)
         else optimizer_adam(params, lr = lr)

  ag_train(model)
  for (epoch in seq_len(pars$epochs)) {
    perm <- sample.int(n)
    for (start in seq(1L, n, by = bs)) {
      idx <- perm[start:min(start + bs - 1L, n)]
      xb  <- ag_tensor(xt[, idx, drop = FALSE])
      yb  <- yt[, idx, drop = FALSE]
      with_grad_tape({
        out  <- model$forward(xb)
        loss <- if (mode == "classification") ag_softmax_cross_entropy_loss(out, yb)
                else ag_mse_loss(out, yb)
      })
      grads <- backward(loss)
      if (is.finite(pars$max_grad_norm)) clip_grad_norm(params, grads, pars$max_grad_norm)
      opt$step(grads)
      opt$zero_grad()
    }
    if (pars$verbose > 0L) {
      cat(sprintf("[%s autograd] epoch %d/%d  loss = %.6f\n",
                  label, epoch, pars$epochs, as.numeric(.ag_data(loss))))
    }
  }
  ag_eval(model)
  model
}

#' Fit a tabular model
#'
#' @param x data.frame or matrix of predictors.
#' @param y Outcome: factor / character (classification) or numeric.
#' @param mode "classification" or "regression".
#' @param spec Hyperparameters (see .ggmlr_tab_defaults); extra entries kept.
#' @param weights Optional observation weights, aligned to the rows of x.
#' @param model_fn Optional builder function(task, n_features, n_out, spec)
#'   returning an uncompiled ggml sequential / functional model or an
#'   ag_sequential module (mlr3's signature; `task` is passed through).
#' @param task Passed to model_fn as is (mlr3 hands its Task; NULL otherwise).
#' @param training_fn Optional loop function(model, x, y, spec) for the
#'   ag_sequential path.
#' @param class_names Class order (mlr3 passes task$class_names); default the
#'   levels of y.
#' @param label Name used in messages and errors.
#' @return A list of class "ggmlr_tab_model": model, class_names, n_features,
#'   feature_names, mode, fit_time, and ag_rebuild_fn on the autograd path.
#' @noRd
.ggmlr_tab_fit <- function(x, y, mode = c("classification", "regression"),
                           spec = list(), weights = NULL, model_fn = NULL,
                           task = NULL, training_fn = NULL, class_names = NULL,
                           label = "ggml") {
  mode <- match.arg(mode)
  spec <- .ggmlr_tab_spec(spec)
  ggml_set_seed(spec$seed)

  feature_names <- colnames(x)
  factors <- .ggmlr_tab_factor_info(x, spec)
  xm <- .ggmlr_tab_x(x, factors = factors)
  yy <- .ggmlr_tab_y(y, mode, class_names)
  n_out <- ncol(yy$y)
  # A user model_fn sees the layout too (it builds .ggmlr_tab_features itself).
  spec$tab_factors <- factors

  builder <- model_fn %||% function(task, n_features, n_out, pars) {
    if (!is.null(pars$tab_factors))
      return(.ggmlr_tab_mlp(pars$tab_factors, n_out, mode, pars$hidden_layers,
                            pars$activation, pars$dropout))
    ggml_default_mlp(
      n_features    = n_features,
      n_out         = n_out,
      task_type     = if (mode == "classification") "classif" else "regr",
      hidden_layers = pars$hidden_layers,
      activation    = pars$activation,
      dropout       = pars$dropout
    )
  }
  model <- builder(task, ncol(xm), n_out, spec)
  if (!inherits(model, c("ggml_sequential_model", "ggml_functional_model",
                         "ag_sequential"))) {
    stop("`model_fn` must return an uncompiled ggml sequential, ",
         "functional, or ag_sequential model (got class: ",
         paste(class(model), collapse = "/"), ").", call. = FALSE)
  }

  out <- list(model = model, class_names = yy$class_names, n_features = ncol(xm),
              feature_names = feature_names, mode = mode, fit_time = NA_real_,
              tab_factors = factors)

  if (inherits(model, "ag_sequential")) {
    if (!is.null(factors))
      stop(label, ": factor predictors are not supported by the autograd ",
           "tradepath (ag_sequential model_fn): ",
           paste(factors$fac, collapse = ", "), call. = FALSE)
    if (!identical(spec$weight_type, "f32"))
      stop(label, ": weight_type = \"", spec$weight_type, "\" is not supported ",
           "by the autograd tradepath (ag_sequential model_fn); use \"f32\".",
           call. = FALSE)
    # The autograd loop runs a constant learning rate for a fixed number of
    # epochs; a schedule or early stopping would change the result, so refuse.
    if (!identical(spec$lr_schedule, "none") || !is.null(spec$patience))
      stop(label, ": lr_schedule and patience are not supported by the ",
           "autograd tradepath (ag_sequential model_fn) yet.", call. = FALSE)
    # Observation weights are only honoured by ggml_fit.
    if (!is.null(weights)) {
      warning(label, ": observation weights are ignored by the autograd ",
              "tradepath (ag_sequential model_fn); only sequential/functional ",
              "models apply them.", call. = FALSE)
    }
    loop <- training_fn %||% function(model, x, y, pars)
      .ggmlr_tab_train_autograd(model, x, y, pars, mode = mode, label = label)
    out$fit_time <- system.time(out$model <- loop(model, xm, yy$y, spec))[["elapsed"]]
    # Zero-arg rebuild closure for marshal: captures dims + spec, NOT the task,
    # so it serializes cheaply (a model_fn that reads `task` is not marshalable
    # on this path).
    nf <- ncol(xm); no <- n_out; spec_snap <- spec
    out$ag_rebuild_fn <- function() builder(NULL, nf, no, spec_snap)
    class(out) <- c("ggmlr_tab_model", "list")
    return(out)
  }

  model <- ggml_compile(model,
                        optimizer     = spec$optimizer,
                        loss          = if (mode == "classification")
                                          "categorical_crossentropy" else "mse",
                        backend       = spec$backend,
                        weight_decay  = spec$weight_decay,
                        # global-norm clipping inside ggml-opt; Inf = off
                        max_grad_norm = spec$max_grad_norm)

  # Order matters at epoch 1: the learning rate is set first, the schedule then
  # takes it as its base, the user's own callbacks come last.
  callbacks <- c(.ggmlr_tab_spec_callbacks(spec), spec$callbacks %||% list())
  if (!is.null(spec$learning_rate))
    callbacks <- c(list(.ggmlr_tab_lr_callback(spec$learning_rate, spec$optimizer)),
                   callbacks)

  fit_args <- list(model,
                   x                = xm,
                   y                = yy$y,
                   epochs           = spec$epochs,
                   batch_size       = spec$batch_size,
                   validation_split = spec$validation_split,
                   verbose          = spec$verbose,
                   callbacks        = callbacks)
  if (!is.null(weights)) fit_args$sample_weight <- as.double(weights)
  out$fit_time <- system.time(out$model <- do.call(ggml_fit, fit_args))[["elapsed"]]
  # The one place parsnip and mlr3 quantize: after training, for prediction.
  if (!identical(spec$weight_type, "f32"))
    out$model <- .ggmlr_tab_quantize(out$model, spec$weight_type, label)

  class(out) <- c("ggmlr_tab_model", "list")
  out
}

# Quantize a fitted engine model. Layers that cannot take the block type fall
# back to f32; under tuning or resampling every fit would repeat that warning,
# so the engine reports it once per session (flag in .ggmlr_state) and stays
# quiet afterwards. The per-layer types remain in model$compilation$quant_types.
# A direct ggml_quantize_model() call still warns every time.
.ggmlr_tab_quantize <- function(model, type, label = "ggml") {
  fb <- NULL
  model <- withCallingHandlers(
    ggml_quantize_model(model, type),
    ggmlr_quant_fallback = function(w) {
      fb <<- w
      invokeRestart("muffleWarning")
    })
  if (!is.null(fb) && !isTRUE(.ggmlr_state$tab_quant_fallback_warned)) {
    .ggmlr_state$tab_quant_fallback_warned <- TRUE
    warning(sprintf(paste0(
      "%s: weight_type = \"%s\": %d dense layer(s) stay f32, their input size ",
      "is not a multiple of %d; on networks this narrow quantization gains ",
      "little. See model$compilation$quant_types. Shown once per session."),
      label, fb$type, fb$n, fb$block), call. = FALSE)
  }
  model
}

#' Raw predictions of a tabular model
#'
#' @param obj A fitted object carrying the core fields (model, mode,
#'   class_names, feature_names).
#' @param new_data data.frame or matrix.
#' @return Classification: probability matrix [rows, classes] with class names
#'   as column names. Regression: numeric vector.
#' @noRd
.ggmlr_tab_predict <- function(obj, new_data) {
  x <- .ggmlr_tab_x(new_data, obj$feature_names, obj[["tab_factors"]])
  model <- obj$model
  # [[ ]], not $: without a "mode" field (objects from before the core, or
  # unmarshaled ones) obj$mode partially matches obj$model and returns the model.
  mode <- obj[["mode"]]
  classif <- identical(mode, "classification") ||
             (is.null(mode) && !is.null(obj[["class_names"]]))

  if (inherits(model, "ag_sequential")) {
    ag_eval(model)
    out <- .ag_data(model$forward(ag_tensor(t(x))))     # [outputs, rows]
    if (!classif) return(as.numeric(out))
    mx   <- apply(out, 2L, max)
    e    <- exp(sweep(out, 2L, mx, "-"))
    prob <- t(sweep(e, 2L, colSums(e), "/"))
  } else {
    raw <- ggml_predict(model, x)
    if (!is.matrix(raw)) raw <- matrix(raw, nrow = nrow(x))
    if (!classif) return(as.double(raw[, 1L]))
    prob <- raw
  }
  colnames(prob) <- obj$class_names
  prob
}

#' Default Search Space for the mlr3 ggml Learners
#'
#' Tuning ranges for \code{lrn("classif.ggml")} / \code{lrn("regr.ggml")}, as
#' \code{paradox::to_tune()} tokens: learning rate, weight decay, batch size and
#' layer width on a log scale, dropout, number of layers, optimizer and
#' learning-rate schedule. Set them on a learner and tune with \pkg{mlr3tuning}.
#'
#' @param factors Logical. \code{TRUE} adds \code{embed_dim_max} (2 to 50, log
#'   scale), the largest embedding size of factor features; use it for tasks
#'   that have them.
#' @return A named list of \code{TuneToken}s.
#' @export
#' @examples
#' \donttest{
#' if (requireNamespace("mlr3", quietly = TRUE)) {
#'   learner <- mlr3::lrn("classif.ggml")
#'   learner$param_set$set_values(.values = ggml_search_space())
#' }
#' }
ggml_search_space <- function(factors = FALSE) {
  if (!requireNamespace("paradox", quietly = TRUE))
    stop("ggml_search_space() needs the 'paradox' package.", call. = FALSE)
  if (!is.logical(factors) || length(factors) != 1L || is.na(factors))
    stop("'factors' must be TRUE or FALSE", call. = FALSE)
  tt <- paradox::to_tune
  c(list(
    learning_rate = tt(1e-4, 1e-1, logscale = TRUE),
    weight_decay  = tt(1e-6, 1e-1, logscale = TRUE),
    batch_size    = tt(16L, 256L, logscale = TRUE),
    units         = tt(16L, 256L, logscale = TRUE),
    n_layers      = tt(1L, 4L),
    dropout       = tt(0, 0.5),
    optimizer     = tt(c("adam", "sgd")),
    lr_schedule   = tt(c("none", "cosine", "step", "decay_expo"))
  ), if (factors) list(embed_dim_max = tt(2L, 50L, logscale = TRUE)))
}

#' Tabular-features node: numeric columns + factor embeddings (internal)
#'
#' @param x The float32 input node, shape c(n_num + length(cards)): numeric
#'   columns first, then one level-code column per factor (0 = unknown / NA).
#' @param n_num Number of numeric columns.
#' @param cards Table rows per factor: number of levels + 1 (row 0 = unknown).
#' @param dims Embedding size per factor.
#' @return A ggml_tensor_node of shape c(n_num + sum(dims)); see the
#'   "tab_features" branch of nn_build_functional_node().
#' @noRd
.ggmlr_tab_features <- function(x, n_num, cards, dims, name = NULL) {
  stopifnot(length(cards) == length(dims), length(cards) >= 1L,
            all(cards >= 2L), all(dims >= 1L), n_num >= 0L)
  structure(list(
    id        = nn_next_node_id(),
    node_type = "tab_features",
    trainable = TRUE,
    config    = list(n_num = as.integer(n_num), cards = as.integer(cards),
                     dims = as.integer(dims),
                     name = name %||% paste0("tab_features_", x$id)),
    parents   = list(x)
  ), class = "ggml_tensor_node")
}
