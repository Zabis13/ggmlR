# Embedding extraction (stage 3 of the parsnip / mlr3 extension): the
# activations of one layer of a trained model, for every row of new data.
#
# One entry point for every model kind -- sequential, functional and
# ag_sequential -- and thin wrappers for the tabular fits (parsnip
# predict(type = "raw"), mlr3 $embed()), which first encode the data with the
# same core as predict(), so factor levels unseen in training get code 0 here
# too.
#
# Layer names come from the same helpers tidy() uses, so "the layer called X"
# and "row i of tidy()" pick the same layer.

# Display name of a sequential layer / functional node / ag layer -- shared
# with tidy.ggmlr_parsnip_model().
.ggmlr_seq_layer_name <- function(ly) as.character(ly$name %||% ly$type %||% NA_character_)
.ggmlr_node_name <- function(node)
  as.character(node$config$name %||% paste0(node$node_type, "_", node$id))
.ggmlr_ag_layer_name <- function(lyr, i)
  as.character(lyr$name %||% paste0("layer", i))

#' Layers of a model in tidy() order
#' @return list(kind, names, refs): refs are layer indices (sequential, ag) or
#'   graph nodes (functional, topological order, inputs left out).
#' @noRd
.ggmlr_layer_refs <- function(model) {
  if (inherits(model, "ag_sequential")) {
    ly <- model$layers
    return(list(kind = "ag", refs = seq_along(ly),
                names = vapply(seq_along(ly), function(i)
                  .ggmlr_ag_layer_name(ly[[i]], i), character(1))))
  }
  if (inherits(model, "ggml_functional_model")) {
    nodes <- Filter(function(n) !identical(n$node_type, "input"),
                    nn_topo_sort(model$outputs))
    return(list(kind = "functional", refs = nodes,
                names = vapply(nodes, .ggmlr_node_name, character(1))))
  }
  if (inherits(model, "ggml_sequential_model")) {
    return(list(kind = "sequential", refs = seq_along(model$layers),
                names = vapply(model$layers, .ggmlr_seq_layer_name, character(1))))
  }
  stop("ggml_embed() needs a ggml sequential, functional or ag_sequential model ",
       "(got class: ", paste(class(model), collapse = "/"), ")", call. = FALSE)
}

#' Position (in .ggmlr_layer_refs order) of the requested layer
#' @noRd
.ggmlr_resolve_layer <- function(model, lr, layer) {
  n <- length(lr$names)
  valid <- paste0("valid names: ", paste(lr$names, collapse = ", "),
                  "; or a row number 1..", n)
  if (is.null(layer)) {
    # Default: the last hidden layer, i.e. what the output layer reads.
    if (lr$kind == "functional") {
      if (length(model$outputs) != 1L)
        stop("the model has ", length(model$outputs), " outputs, so there is no ",
             "single last hidden layer: pass `layer` (", valid, ")", call. = FALSE)
      par <- model$outputs[[1]]$parents
      if (length(par) != 1L || identical(par[[1]]$node_type, "input"))
        stop("the output layer has no single hidden layer before it: pass `layer` (",
             valid, ")", call. = FALSE)
      ids <- vapply(lr$refs, function(nd) as.character(nd$id), character(1))
      return(match(as.character(par[[1]]$id), ids))
    }
    if (n < 2L)
      stop("the model has a single layer, so there is no hidden layer to embed ",
           "with; pass `layer` (", valid, ")", call. = FALSE)
    return(n - 1L)
  }
  if (is.numeric(layer)) {
    if (length(layer) != 1L || is.na(layer) || layer != round(layer) ||
        layer < 1 || layer > n)
      stop("`layer` = ", paste(layer, collapse = ", "), " is not a layer row (",
           valid, ")", call. = FALSE)
    return(as.integer(layer))
  }
  if (is.character(layer) && length(layer) == 1L && !is.na(layer)) {
    hit <- which(lr$names == layer)
    if (length(hit) == 0L)
      stop("no layer named '", layer, "' (", valid, ")", call. = FALSE)
    if (length(hit) > 1L)
      stop("the name '", layer, "' is not unique (rows ", paste(hit, collapse = ", "),
           "); pass the row number instead (", valid, ")", call. = FALSE)
    return(hit)
  }
  stop("`layer` must be NULL, one layer name or one row number (", valid, ")",
       call. = FALSE)
}

#' Layer Activations (Embeddings) of a Trained Model
#'
#' Runs new data through a trained model up to one layer and returns that
#' layer's output, one row per observation. Typical use: the last hidden layer
#' as learned features for another model, or the output of the factor-embedding
#' block of a tabular model.
#'
#' The network runs in inference mode: dropout is off and batch normalization
#' uses its running statistics, so the result is deterministic. Only the part of
#' the network the chosen layer depends on is computed; in a functional model,
#' inputs it does not depend on are dropped (pass only the ones it needs, in
#' the order of the model's inputs).
#'
#' @param model A trained \code{ggml_sequential_model} (compiled),
#'   \code{ggml_functional_model} or \code{ag_sequential}.
#' @param x New data in the form the model's \code{ggml_predict()} takes (for an
#'   \code{ag_sequential}: a numeric matrix, rows = observations).
#' @param layer The layer: a name as shown in the \code{layer} column of
#'   \code{tidy()} (\code{ag_sequential}: the layer's \code{name}, else
#'   \code{"layer<i>"}), or a row number of that table. Default \code{NULL}: the
#'   last hidden layer, the one the output layer reads. A name that is missing
#'   or not unique is an error listing the valid choices.
#' @param batch_size Batch size of the forward pass.
#' @return A numeric matrix: rows = observations (same order as \code{x}),
#'   columns \code{emb_1}, \code{emb_2}, ... = the layer's units. A layer with
#'   more than one axis (convolution, sequence) is flattened in ggml's memory
#'   order -- the same order \code{ggml_predict()} returns for a model that ends
#'   at that layer.
#' @section Quantized models:
#'   Embeddings of a model whose weights are quantized after training can differ
#'   slightly from those of the full-precision model.
#' @export
#' @examples
#' \donttest{
#' x <- matrix(rnorm(200), 50, 4)
#' y <- matrix(rnorm(50), 50, 1)
#' m <- ggml_model_sequential() |>
#'   ggml_layer_dense(8L, activation = "relu", input_shape = 4L) |>
#'   ggml_layer_dense(1L)
#' m <- ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
#' m <- ggml_fit(m, x, y, epochs = 2L, verbose = 0L)
#' e <- ggml_embed(m, x)          # the 8 hidden units, 50 x 8
#' }
ggml_embed <- function(model, x, layer = NULL, batch_size = 32L) {
  lr <- .ggmlr_layer_refs(model)
  k  <- .ggmlr_resolve_layer(model, lr, layer)

  out <- switch(lr$kind,
    ag = {
      if (!is.matrix(x)) x <- as.matrix(x)
      storage.mode(x) <- "double"
      was_training <- isTRUE(model$training)
      ag_eval(model)
      on.exit(if (was_training) ag_train(model), add = TRUE)
      h <- ag_tensor(t(x))                          # ag works on [features, batch]
      for (lyr in model$layers[seq_len(k)]) h <- lyr$forward(h)
      t(.ag_data(h))                                # back to [rows, units]
    },
    sequential = {
      if (!isTRUE(model$compiled))
        stop("the model must be compiled (and trained) first", call. = FALSE)
      head <- model
      head$layers <- model$layers[seq_len(k)]
      ggml_predict(head, x, batch_size = batch_size)
    },
    functional = {
      node <- lr$refs[[k]]
      anc  <- .ggmlr_ancestor_ids(node)
      in_ids <- vapply(model$inputs, function(n) as.character(n$id), character(1))
      keep <- in_ids %in% anc
      head <- model
      head$inputs  <- model$inputs[keep]
      head$outputs <- list(node)
      head$history <- NULL
      x_list <- if (is.list(x) && !is.data.frame(x)) x else list(x)
      if (length(x_list) == length(keep) && length(keep) > 1L) x_list <- x_list[keep]
      x_head <- if (length(x_list) == 1L) x_list[[1]] else x_list
      ggml_predict(head, x_head, batch_size = batch_size)
    })

  n <- if (is.matrix(x) || is.data.frame(x)) nrow(x) else
       if (is.list(x)) NROW(x[[1]]) else dim(x)[1]
  if (!is.matrix(out)) out <- matrix(out, nrow = n)
  storage.mode(out) <- "double"
  dimnames(out) <- list(NULL, paste0("emb_", seq_len(ncol(out))))
  out
}

# ids of a node and all its ancestors
.ggmlr_ancestor_ids <- function(node) {
  seen <- character(0)
  walk <- function(n) {
    id <- as.character(n$id)
    if (id %in% seen) return(invisible(NULL))
    seen <<- c(seen, id)
    for (p in n$parents) walk(p)
  }
  walk(node)
  seen
}

#' Embeddings of a tabular fit (parsnip / mlr3 objects)
#'
#' new_data is encoded exactly as .ggmlr_tab_predict() does (same columns, same
#' factor codes; unseen levels -> 0 with a warning).
#' @noRd
.ggmlr_tab_embed <- function(obj, new_data, layer = NULL) {
  x <- .ggmlr_tab_x(new_data, obj[["feature_names"]], obj[["tab_factors"]])
  ggml_embed(obj[["model"]], x, layer = layer)
}
