# ============================================================================
# tidymodels / parsnip: "ggml" engine for linear_reg(), logistic_reg() and
# multinom_reg().
#
# A linear model is the MLP engine without hidden layers: ggml_default_mlp()
# with hidden_layers = integer(0) is one dense layer (weights + bias), with a
# softmax for classification. Fitting reuses ggmlr_parsnip_fit_regr() /
# ggmlr_parsnip_fit_classif(), predicting the shared
# predict.ggmlr_parsnip_model(), so the outputs follow the parsnip contract
# (.pred; .pred_class; .pred_{level}).
#
# Registered from .onLoad() (make_linear_ggml(), via .register_parsnip), so
# show_engines() lists the engine without calling anything here first;
# parsnip stays in Suggests.
# ============================================================================

make_linear_ggml <- function() {
  specs <- list(
    list(model = "linear_reg",   mode = "regression",
         fit = "ggmlr_parsnip_fit_linear",   preds = "numeric"),
    list(model = "logistic_reg", mode = "classification",
         fit = "ggmlr_parsnip_fit_logistic", preds = c("class", "prob")),
    list(model = "multinom_reg", mode = "classification",
         fit = "ggmlr_parsnip_fit_multinom", preds = c("class", "prob"))
  )
  for (s in specs) {
    parsnip::set_model_engine(s$model, mode = s$mode, eng = "ggml")
    parsnip::set_dependency(s$model, eng = "ggml", pkg = "ggmlR")

    # penalty -> decoupled weight decay; mixture is mapped only so that a
    # non-zero value reaches the fit and is refused there, instead of being
    # dropped without a word.
    parsnip::set_model_arg(s$model, "ggml", "penalty", "penalty",
                           func = list(pkg = "dials", fun = "penalty"),
                           has_submodel = FALSE)
    parsnip::set_model_arg(s$model, "ggml", "mixture", "mixture",
                           func = list(pkg = "dials", fun = "mixture"),
                           has_submodel = FALSE)

    parsnip::set_fit(
      model = s$model, eng = "ggml", mode = s$mode,
      value = list(interface = "matrix", protect = c("x", "y"),
                   func = c(pkg = "ggmlR", fun = s$fit), defaults = list())
    )
    # The intercept is the dense layer's bias, so parsnip must not add an
    # "(Intercept)" column; factors become indicator columns.
    parsnip::set_encoding(
      model = s$model, eng = "ggml", mode = s$mode,
      options = list(predictor_indicators = "one_hot",
                     compute_intercept    = FALSE,
                     remove_intercept     = TRUE,
                     allow_sparse_x       = FALSE)
    )
    for (tp in s$preds) {
      parsnip::set_pred(
        model = s$model, eng = "ggml", mode = s$mode, type = tp,
        value = list(pre = NULL, post = NULL, func = c(fun = "predict"),
                     args = list(object   = rlang::expr(object$fit),
                                 new_data = rlang::expr(new_data),
                                 type     = tp))
      )
    }
  }
  invisible(TRUE)
}

# penalty must be a weight decay in [0, 1]; mixture must be 0 (L2 only).
.ggmlr_linear_check <- function(penalty, mixture, model) {
  if (!is.numeric(penalty) || length(penalty) != 1L || is.na(penalty) ||
      penalty < 0 || penalty > 1)
    stop(sprintf("%s() with the ggml engine: penalty must be one number in [0, 1] (got %s)",
                 model, paste(format(penalty), collapse = ", ")), call. = FALSE)
  if (!is.numeric(mixture) || length(mixture) != 1L || is.na(mixture) || mixture != 0)
    stop(sprintf(paste0("%s() with the ggml engine supports only an L2 penalty ",
                        "(mixture = 0); mixture = %s asks for an L1 / elastic-net ",
                        "penalty, which it does not implement"),
                 model, paste(format(mixture), collapse = ", ")), call. = FALSE)
  invisible(TRUE)
}

#' parsnip ggml engine for linear models
#'
#' Internal fit wrappers called by parsnip for \code{linear_reg()},
#' \code{logistic_reg()} and \code{multinom_reg()} with
#' \code{set_engine("ggml")}. Not intended for direct use.
#'
#' The model is one dense layer (weights and a bias, which is the intercept),
#' with a softmax for the classifiers, fitted by Adam on mean squared error or
#' cross-entropy. The solution is therefore iterative, not the closed form of
#' \code{lm()} / \code{glm()}: it approaches theirs as \code{epochs} grows,
#' faster on standardized predictors.
#'
#' \code{penalty} is applied as decoupled weight decay (AdamW) in
#' \code{[0, 1]} -- an L2 penalty, but not on the scale of glmnet's
#' \code{lambda}, so values do not carry over between engines. \code{mixture}
#' must be 0: L1 and elastic-net penalties are not implemented.
#' \code{logistic_reg()} needs a two-class outcome; use \code{multinom_reg()}
#' for more classes.
#'
#' @param x Numeric predictor matrix (factors already as indicator columns).
#' @param y Numeric response (\code{linear_reg}) or factor of classes.
#' @param penalty Weight decay in \code{[0, 1]} (L2); 0 = none.
#' @param mixture Must be 0.
#' @param epochs Training epochs.
#' @param learn_rate Adam learning rate.
#' @param batch_size Minibatch size.
#' @param optimizer \code{"adam"} or \code{"sgd"}.
#' @param backend \code{"auto"}, \code{"cpu"} or \code{"vulkan"}.
#' @param seed Optional integer seed for reproducible initialisation and
#'   training.
#' @param verbose Verbosity level (0/1/2).
#' @param callbacks List of ggmlR callbacks.
#' @param ... Unused.
#' @return A fitted \code{ggmlr_parsnip_model}.
#' @keywords internal
#' @export
ggmlr_parsnip_fit_linear <- function(x, y, penalty = 0, mixture = 0,
                                     epochs = 100L, learn_rate = 0.01,
                                     batch_size = 32L, optimizer = "adam",
                                     backend = "auto", seed = NULL,
                                     verbose = 0L, callbacks = list(), ...) {
  .ggmlr_linear_check(penalty, mixture, "linear_reg")
  ggmlr_parsnip_fit_regr(x, y, hidden_layers = integer(0), epochs = epochs,
                         dropout = 0, learn_rate = learn_rate,
                         batch_size = batch_size, verbose = verbose,
                         callbacks = callbacks, optimizer = optimizer,
                         backend = backend, seed = seed, weight_decay = penalty)
}

#' @rdname ggmlr_parsnip_fit_linear
#' @export
ggmlr_parsnip_fit_logistic <- function(x, y, penalty = 0, mixture = 0,
                                       epochs = 100L, learn_rate = 0.01,
                                       batch_size = 32L, optimizer = "adam",
                                       backend = "auto", seed = NULL,
                                       verbose = 0L, callbacks = list(), ...) {
  .ggmlr_linear_check(penalty, mixture, "logistic_reg")
  if (!is.factor(y) || nlevels(y) != 2L)
    stop(sprintf(paste0("logistic_reg() with the ggml engine needs a two-class ",
                        "outcome (got %d classes); use multinom_reg() for more"),
                 if (is.factor(y)) nlevels(y) else length(unique(y))), call. = FALSE)
  ggmlr_parsnip_fit_classif(x, y, hidden_layers = integer(0), epochs = epochs,
                            dropout = 0, learn_rate = learn_rate,
                            batch_size = batch_size, verbose = verbose,
                            callbacks = callbacks, optimizer = optimizer,
                            backend = backend, seed = seed, weight_decay = penalty)
}

#' @rdname ggmlr_parsnip_fit_linear
#' @export
ggmlr_parsnip_fit_multinom <- function(x, y, penalty = 0, mixture = 0,
                                       epochs = 100L, learn_rate = 0.01,
                                       batch_size = 32L, optimizer = "adam",
                                       backend = "auto", seed = NULL,
                                       verbose = 0L, callbacks = list(), ...) {
  .ggmlr_linear_check(penalty, mixture, "multinom_reg")
  if (!is.factor(y) || nlevels(y) < 2L)
    stop("multinom_reg() with the ggml engine needs a factor outcome with at least two classes",
         call. = FALSE)
  ggmlr_parsnip_fit_classif(x, y, hidden_layers = integer(0), epochs = epochs,
                            dropout = 0, learn_rate = learn_rate,
                            batch_size = batch_size, verbose = verbose,
                            callbacks = callbacks, optimizer = optimizer,
                            backend = backend, seed = seed, weight_decay = penalty)
}
