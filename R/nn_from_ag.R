# nn_from_ag(): ag_* modules as a sequential nn_* model -- the reverse of
# ag_from_nn().
#
# An explicit table: each ag_* module maps to one nn_* layer (an activation
# module folds into the layer before it), and anything outside the table is an
# error naming the module by its path (3.2 = module 2 of the ag_sequential at
# position 3). Nothing is skipped. Only weights and batch-norm buffers move;
# optimizer state does not. The weights go where ggml_load_model() puts them
# (layers[[i]]$weights_data, in ggml memory order), so the graph builder loads
# them on the first compile / predict / fit.

#' Convert ag_* modules to a sequential nn_* model
#'
#' The reverse of \code{\link{ag_from_nn}}: builds a
#' \code{\link{ggml_model_sequential}} model whose layers compute what the
#' modules of an \code{\link{ag_sequential}} compute, with the weights copied.
#' Compile it with \code{\link{ggml_compile}} before \code{ggml_predict()} /
#' \code{ggml_fit()}.
#'
#' @details
#' \strong{Modules.} Nested \code{ag_sequential}s are flattened.
#' \describe{
#'   \item{\code{\link{ag_linear}}}{dense, with its activation.}
#'   \item{\code{\link{ag_conv2d_layer}}}{conv_2d: dilation 1, padding 0
#'     (\code{"valid"}) or \code{floor(k / 2)} with an odd kernel
#'     (\code{"same"}) on both axes.}
#'   \item{\code{\link{ag_batch_norm}}, \code{\link{ag_layer_norm}},
#'     \code{\link{ag_rms_norm}}}{batch_norm (gamma, beta, running statistics,
#'     eps, momentum), layer_norm, rms_norm, on a feature vector.}
#'   \item{\code{\link{ag_dropout}}}{dropout with the same \code{rate}
#'     (\code{stochastic = TRUE}, the inverted dropout \code{ag_dropout}
#'     does, unless the module came from an \code{nn_*} dropout).}
#'   \item{modules made by \code{ag_from_nn()}}{their \code{nn_*} layers back:
#'     activations (folded into the dense / convolution before them, which
#'     must have none), max / global pooling, conv_1d, embedding, lstm, gru,
#'     batch_norm per channel.}
#' }
#' Bare \code{\link{ag_lstm}}, \code{\link{ag_gru}} and
#' \code{\link{ag_embedding}} are refused: they take a list of steps or index
#' vectors, not one column per sample, so the \code{nn_*} model would read its
#' input differently -- use the modules \code{ag_from_nn()} makes. A GRU with
#' \code{reset_after = TRUE} (the PyTorch formula) has no \code{nn_*}
#' counterpart: \code{nn_*} applies the reset before the recurrent product.
#'
#' \strong{Input shape.} Taken from the first module that knows it
#' (\code{ag_linear}, \code{ag_conv2d_layer}, the norms, the modules from
#' \code{ag_from_nn()}). \code{input_shape}, when given, must agree with it;
#' it is required when the model starts with a module that does not know its
#' input (dropout).
#'
#' @param model An \code{\link{ag_sequential}}.
#' @param input_shape Optional input shape in \code{nn_*} terms (e.g.
#'   \code{c(H, W, C)}), checked against the one the first module gives.
#' @return An uncompiled \code{\link{ggml_model_sequential}} model carrying the
#'   weights. A module whose parameters all have \code{requires_grad = FALSE}
#'   gives a layer with \code{trainable = FALSE}.
#' @seealso \code{\link{ag_from_nn}}
#' @export
#' @examples
#' \donttest{
#' net <- ag_sequential(ag_linear(4L, 8L, activation = "relu"),
#'                      ag_linear(8L, 3L, activation = "softmax"))
#' m <- nn_from_ag(net)
#' m <- ggml_compile(m, optimizer = "adam", loss = "categorical_crossentropy")
#' p <- ggml_predict(m, matrix(rnorm(5 * 4), 5, 4))   # [5, 3]
#' }
nn_from_ag <- function(model, input_shape = NULL) {
  if (!inherits(model, "ag_sequential"))
    stop("nn_from_ag(): `model` must be an ag_sequential; got class '",
         paste(class(model), collapse = "/"), "'", call. = FALSE)
  mods <- .nfa_flatten(model$layers, character(0))
  if (!length(mods)) stop("nn_from_ag(): the model has no modules", call. = FALSE)

  st <- new.env(parent = emptyenv())
  st$m <- ggml_model_sequential()
  st$rank <- NA_integer_          # rank of the current nn_* shape, NA = unknown
  st$shape <- NULL                # the input shape the first module gives
  for (k in seq_along(mods)) .nfa_module(st, mods[[k]]$mod, mods[[k]]$path, k == 1L)

  if (!is.null(input_shape)) {
    input_shape <- as.integer(input_shape)
    if (!is.null(st$shape) && !identical(input_shape, as.integer(st$shape)))
      stop(sprintf("nn_from_ag(): input_shape c(%s) disagrees with c(%s) from the first module",
                   paste(input_shape, collapse = ", "), paste(st$shape, collapse = ", ")),
           call. = FALSE)
    st$shape <- input_shape
  }
  if (is.null(st$shape))
    stop("nn_from_ag(): the first module does not know its input shape; give input_shape",
         call. = FALSE)
  st$m$input_shape <- as.integer(st$shape)
  st$m
}

# Nested ag_sequentials -> one list of list(mod, path).
.nfa_flatten <- function(layers, prefix) {
  out <- list()
  for (i in seq_along(layers)) {
    p <- c(prefix, as.character(i))
    l <- layers[[i]]
    if (inherits(l, "ag_sequential")) out <- c(out, .nfa_flatten(l$layers, p))
    else out[[length(out) + 1L]] <- list(mod = l, path = paste(p, collapse = "."))
  }
  out
}

# One module -> one nn_* layer appended to st$m (or an activation folded into
# the last one), by the first registry entry whose ag_match() accepts it.
.nfa_module <- function(st, mod, path, first) {
  cls <- if (is.environment(mod)) class(mod)[1L] else if (is.list(mod)) "list" else class(mod)[1L]
  what <- sprintf("module %s (%s)", path, cls)
  fail <- function(why) stop("nn_from_ag(): ", what, " ", why, call. = FALSE)

  if (inherits(mod, c("ag_lstm", "ag_gru", "ag_lstm_cell", "ag_gru_cell", "ag_embedding")))
    fail(paste0("is a bare recurrent / embedding module: it takes steps or indices, not ",
                "one column per sample, so the nn_* model would read its input ",
                "differently; use the module ag_from_nn() makes"))
  if (inherits(mod, "ag_graph_from_nn"))
    fail("is a converted functional model; nn_from_ag() builds sequential models only")
  entry <- NULL
  for (e in .AG_NN_REGISTRY)
    if (is.function(e$ag_match) && isTRUE(e$ag_match(mod))) { entry <- e; break }
  if (is.null(entry)) fail("has no nn_* counterpart in nn_from_ag()")

  params <- if (is.environment(mod) || is.list(mod)) .layer_params(mod) else list()
  frozen <- length(params) > 0L &&
    all(!vapply(params, function(p) isTRUE(p$requires_grad), logical(1)))
  cx <- list(
    mod = mod, st = st, first = first, fail = fail,
    need_rank = function(r, why) if (!is.na(st$rank) && st$rank != r) fail(why),
    set_shape = function(s) if (first) st$shape <- as.integer(s),
    add = function(m, wd = NULL) {        # m: the model with the new layer last
      n <- length(m$layers)
      if (!is.null(wd)) m$layers[[n]]$weights_data <- wd
      if (frozen) m$layers[[n]]$trainable <- FALSE
      st$m <- m
    },
    flat_if_needed = function()
      if (!is.na(st$rank) && st$rank > 1L) st$m <- ggml_layer_flatten(st$m)
  )
  entry$to_nn(cx)
  invisible()
}
