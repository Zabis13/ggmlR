# Copying trained weights from one model into another of the same
# architecture, in memory. The copy goes where ggml_load_model() puts weights
# (sequential: each layer's weights_data; functional: node_weights_data), which
# the graph builders read before any live tensor, so nothing is rebuilt here:
# the next ggml_predict() / ggml_fit() builds its graph from the copied values,
# and checks them against the tensors it creates (nn_check_saved_weights).

#' Copy Weights Between Models
#'
#' Copies the trained weights of \code{from} into \code{to}, a model of the same
#' architecture, without a file round trip (\code{\link{ggml_save_weights}} /
#' \code{\link{ggml_load_weights}}). Useful for a warm start, keeping the best
#' weights of several runs, or an ensemble of copies trained further apart.
#'
#' Layers are matched in order: by position for sequential models, in
#' topological order of the weighted nodes for functional models (a shared
#' layer counts once). Their types must match; tensor sizes are checked when
#' \code{to} already has weights, otherwise when its graph is first built (the
#' first \code{ggml_predict()} or \code{ggml_fit()}), as after
#' \code{\link{ggml_load_model}}. Batch-norm running statistics are copied
#' with the weights. The configuration of \code{to} -- compilation, backend,
#' frozen layers -- is kept; a quantized \code{to} (see
#' \code{\link{ggml_quantize_model}}) is quantized again from the new weights.
#'
#' @param from A trained (or loaded) \code{ggml_sequential_model} or
#'   \code{ggml_functional_model}.
#' @param to A model of the same class and architecture.
#' @return \code{to}, holding the weights of \code{from}.
#' @export
#' @examples
#' \donttest{
#' build <- function() {
#'   m <- ggml_model_sequential() |>
#'     ggml_layer_dense(8L, activation = "relu", input_shape = 4L) |>
#'     ggml_layer_dense(1L)
#'   ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
#' }
#' x <- matrix(rnorm(160), 40, 4)
#' y <- matrix(rowSums(x), ncol = 1L)
#' a <- ggml_fit(build(), x, y, epochs = 2L, verbose = 0L)
#' b <- ggml_copy_weights(a, build())
#' all.equal(ggml_predict(a, x), ggml_predict(b, x))
#' }
ggml_copy_weights <- function(from, to) {
  cls <- c("ggml_sequential_model", "ggml_functional_model")
  if (!inherits(from, cls) || !inherits(to, cls))
    stop("ggml_copy_weights() needs two ggml sequential or functional models",
         call. = FALSE)
  if (!identical(inherits(from, cls, which = TRUE) > 0L,
                 inherits(to,   cls, which = TRUE) > 0L))
    stop("ggml_copy_weights(): 'from' and 'to' must both be sequential or ",
         "both functional", call. = FALSE)

  to <- if (inherits(to, "ggml_sequential_model"))
    nn_copy_weights_seq(from, to) else nn_copy_weights_fun(from, to)

  # Stored quantized bytes belong to the old weights.
  if (!identical(nn_model_weight_type(to), "f32"))
    to <- nn_restore_quant(to, to$compilation)
  to
}

# The weight values of one layer: R vectors when the layer carries them (they
# win at graph build), otherwise the live tensors, restricted to the names
# ggml_save_model() writes for that type.
nn_layer_weight_values <- function(tensors, data, type) {
  if (length(data)) return(data)
  keep <- if (identical(type, "custom")) names(tensors)      # its own names
          else intersect(names(tensors), c(NN_SAVED_WEIGHTS[[type]], NN_SAVED_OPTIONAL))
  vals <- lapply(tensors[keep], function(t)
    if (is.null(t)) NULL else ggml_backend_tensor_get_data(t))
  vals[!vapply(vals, is.null, logical(1))]
}

# Compare with the weights `to` already has; sizes it does not have yet are
# checked at its first graph build.
nn_copy_check_sizes <- function(src, dst, where) {
  for (nm in intersect(names(src), names(dst)))
    if (length(src[[nm]]) != length(dst[[nm]]))
      stop(sprintf("ggml_copy_weights(): %s: '%s' has %d values in 'from', %d in 'to'",
                   where, nm, length(src[[nm]]), length(dst[[nm]])), call. = FALSE)
}

nn_copy_weights_seq <- function(from, to) {
  nf <- length(from$layers)
  if (nf != length(to$layers))
    stop("ggml_copy_weights(): 'from' has ", nf, " layers, 'to' has ",
         length(to$layers), call. = FALSE)
  vals <- vector("list", nf)
  for (i in seq_len(nf)) {
    lf <- from$layers[[i]]
    lt <- to$layers[[i]]
    if (!identical(lf$type, lt$type))
      stop(sprintf("ggml_copy_weights(): layer %d is '%s' in 'from', '%s' in 'to'",
                   i, lf$type, lt$type), call. = FALSE)
    vals[[i]] <- nn_layer_weight_values(lf$weights, lf$weights_data, lf$type)
    nn_copy_check_sizes(vals[[i]],
                        nn_layer_weight_values(lt$weights, lt$weights_data, lt$type),
                        sprintf("layer %d", i))
  }
  if (!any(lengths(vals) > 0L))
    stop("ggml_copy_weights(): 'from' has no weights -- fit or load it first",
         call. = FALSE)
  for (i in seq_len(nf)) {
    if (!length(vals[[i]])) next
    # Leave the layer as ggml_load_model() would: values, no live tensors, so
    # ggml_save_model() and the graph builder both see the copy.
    to$layers[[i]]$weights      <- list()
    to$layers[[i]]$weights_data <- vals[[i]]
  }
  to
}

# Weighted nodes of a functional model in topological order; a shared layer
# keeps only its first application, which is where its weights are stored.
nn_weighted_nodes <- function(model) {
  seen <- character(0)
  out  <- list()
  for (node in nn_topo_sort(model$outputs)) {
    weighted <- node$node_type %in% names(NN_SAVED_WEIGHTS) ||
                (identical(node$node_type, "custom") && length(node$config$weights) > 0L)
    if (!weighted) next
    lid <- node$layer_id
    if (!is.null(lid) && node$node_type %in% .nn_shareable_node_types) {
      if (lid %in% seen) next
      seen <- c(seen, lid)
    }
    out[[length(out) + 1L]] <- node
  }
  out
}

nn_copy_weights_fun <- function(from, to) {
  nf <- nn_weighted_nodes(from)
  nt <- nn_weighted_nodes(to)
  if (length(nf) != length(nt))
    stop("ggml_copy_weights(): 'from' has ", length(nf), " weighted layers, ",
         "'to' has ", length(nt), call. = FALSE)
  # [[ ]]: $node_weights would partially match node_weights_data.
  fw <- from[["node_weights"]]; fd <- from[["node_weights_data"]]
  tw <- to[["node_weights"]];   td <- to[["node_weights_data"]]
  data <- list()
  for (k in seq_along(nf)) {
    a <- nf[[k]]; b <- nt[[k]]
    where <- sprintf("weighted layer %d ('%s')", k, b$config$name %||% b$node_type)
    if (!identical(a$node_type, b$node_type))
      stop(sprintf("ggml_copy_weights(): %s is '%s' in 'from', '%s' in 'to'",
                   where, a$node_type, b$node_type), call. = FALSE)
    v <- nn_layer_weight_values(fw[[a$id]], fd[[a$id]], a$node_type)
    if (!length(v)) next
    nn_copy_check_sizes(v, nn_layer_weight_values(tw[[b$id]], td[[b$id]], b$node_type),
                        where)
    data[[b$id]] <- v
  }
  if (!length(data))
    stop("ggml_copy_weights(): 'from' has no weights -- fit or load it first",
         call. = FALSE)
  # As after ggml_load_model(): values only, keyed by the node ids of `to`.
  to[["node_weights"]]      <- NULL
  to[["node_weights_data"]] <- data
  to
}
