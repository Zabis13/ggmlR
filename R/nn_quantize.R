# Post-training weight quantization for prediction.
#
# Training always runs in f32. ggml_quantize_model() picks a storage type for
# the weight matrix of every dense layer, quantizes the trained f32 weights
# once and keeps the result in model$compilation$quant; ggml_predict() then
# builds those tensors with that type and uploads the stored bytes. The f32
# weights stay in the model untouched, so ggml_quantize_model(model, "f32")
# restores exact prediction.
#
# Biases, embeddings, normalisation, conv and recurrent weights stay f32.

NN_WEIGHT_TYPES <- c("f32", "f16", "q8_0", "q4_0")

nn_weight_type_code <- function(type) {
  switch(type,
         f32  = GGML_TYPE_F32,
         f16  = GGML_TYPE_F16,
         q8_0 = GGML_TYPE_Q8_0,
         q4_0 = GGML_TYPE_Q4_0)
}

nn_check_weight_type <- function(x, arg = "type") {
  if (!is.character(x) || length(x) != 1L || !x %in% NN_WEIGHT_TYPES)
    stop("'", arg, "' must be one of ",
         paste0('"', NN_WEIGHT_TYPES, '"', collapse = ", "), call. = FALSE)
  x
}

# The weight type the model predicts with ("f32" when never quantized).
nn_model_weight_type <- function(model) {
  model$compilation$weight_type %||% "f32"
}

# Training on top of quantized weights would leave the stored bytes stale.
nn_stop_if_quantized <- function(model, where) {
  if (inherits(model, c("ggml_sequential_model", "ggml_functional_model")) &&
      !identical(nn_model_weight_type(model), "f32"))
    stop(where, ": the model is quantized for prediction (weight_type = \"",
         nn_model_weight_type(model), "\"); call ",
         "ggml_quantize_model(model, \"f32\") before training it further",
         call. = FALSE)
  invisible(NULL)
}

#' Quantize Model Weights for Prediction
#'
#' Stores the weight matrices of the dense layers of a trained model in a
#' lower-precision type for \code{\link{ggml_predict}}. Training stays in f32:
#' the f32 weights are kept, and \code{type = "f32"} returns to them. Biases,
#' embeddings, normalisation, convolution and recurrent weights are not
#' quantized.
#'
#' The block types \code{"q8_0"} and \code{"q4_0"} need the input size of a
#' layer to be a multiple of 32; a layer where it is not stays f32, with one
#' warning naming those layers. \code{"f16"} applies to every dense layer.
#' The warning has class \code{"ggmlr_quant_fallback"} (fields \code{n},
#' \code{block}, \code{type}), so it can be caught or muffled by class, e.g.
#' \code{withCallingHandlers(..., ggmlr_quant_fallback = function(w)
#' invokeRestart("muffleWarning"))}. The parsnip engine and the mlr3 learners
#' report it once per R session instead (once per process under parallel
#' workers); the chosen types are always in \code{model$compilation$quant_types}.
#'
#' A quantized model cannot be trained further (\code{ggml_fit()},
#' \code{ggml_fit_generator()} and \code{ggml_trainer()} stop): quantize it
#' back to \code{"f32"} first. \code{ggml_save_model()} keeps the choice and
#' \code{ggml_load_model()} quantizes again from the saved f32 weights.
#'
#' @param model A compiled and trained \code{ggml_sequential_model} or
#'   \code{ggml_functional_model}.
#' @param type Weight type: \code{"f32"} (no quantization), \code{"f16"},
#'   \code{"q8_0"} or \code{"q4_0"}.
#' @param keep_output Logical. \code{TRUE} (default) keeps the dense layers
#'   that produce a model output in f32: the last layer is the most sensitive
#'   to quantization error and usually the smallest.
#' @return The model, with \code{model$compilation$weight_type} set and the
#'   chosen type of every dense layer in \code{model$compilation$quant_types}.
#' @export
#' @examples
#' \donttest{
#' model <- ggml_model_sequential() |>
#'   ggml_layer_dense(64L, activation = "relu", input_shape = 32L) |>
#'   ggml_layer_dense(1L)
#' model <- ggml_compile(model, optimizer = "adam", loss = "mse",
#'                       backend = "cpu")
#' x <- matrix(rnorm(64 * 32), 64, 32)
#' model <- ggml_fit(model, x, matrix(rnorm(64)), epochs = 1L, batch_size = 32L,
#'                   verbose = 0L)
#' q <- ggml_quantize_model(model, "q8_0")
#' q$compilation$quant_types
#' max(abs(ggml_predict(q, x) - ggml_predict(model, x)))
#' }
ggml_quantize_model <- function(model, type = "f32", keep_output = TRUE) {
  if (!inherits(model, c("ggml_sequential_model", "ggml_functional_model")))
    stop("ggml_quantize_model() needs a ggml sequential or functional model",
         call. = FALSE)
  if (!isTRUE(model$compiled) || is.null(model$compilation))
    stop("ggml_quantize_model(): compile the model first", call. = FALSE)
  type <- nn_check_weight_type(type)
  if (!is.logical(keep_output) || length(keep_output) != 1L || is.na(keep_output))
    stop("'keep_output' must be TRUE or FALSE", call. = FALSE)

  model$compilation$weight_type <- type
  model$compilation$keep_output <- keep_output
  model$compilation$quant       <- NULL
  model$compilation$quant_types <- NULL
  if (identical(type, "f32")) return(model)

  dense <- nn_quant_dense_weights(model)
  if (!length(dense))
    stop("ggml_quantize_model(): the model has no trained dense weights to ",
         "quantize -- fit it first", call. = FALSE)

  code  <- nn_weight_type_code(type)
  blck  <- ggml_blck_size(code)
  quant <- list()
  types <- character(0)
  fallback <- character(0)
  for (key in names(dense)) {
    d <- dense[[key]]
    fan_in <- length(d$w) %/% d$units
    t <- if (keep_output && d$is_output) {
      "f32"
    } else if (fan_in %% blck != 0L) {
      fallback <- c(fallback, sprintf("%s (input size %d)", d$label, fan_in))
      "f32"
    } else type
    types[[d$label]] <- t
    if (identical(t, "f32")) next
    data <- if (ggml_is_quantized(code))
      ggml_quantize_chunk(code, d$w, d$units, fan_in) else NULL
    quant[[key]] <- list(type = code, data = data)
  }
  if (length(fallback))
    warning(structure(class = c("ggmlr_quant_fallback", "warning", "condition"),
      list(message = paste0(
             sprintf("ggml_quantize_model(): %d dense layer(s) stay f32, their ",
                     length(fallback)),
             sprintf("input size is not a multiple of %d: ", blck),
             paste(fallback, collapse = ", ")),
           call = NULL, n = length(fallback), block = blck, type = type)))

  model$compilation$quant       <- quant
  model$compilation$quant_types <- types
  model
}

# The trained f32 weight matrices of the dense layers, keyed the way the graph
# builders look them up (sequential: layer index; functional: node id), each
# with its unit count, a label and whether it produces a model output.
nn_quant_dense_weights <- function(model) {
  out <- list()
  if (inherits(model, "ggml_sequential_model")) {
    n <- length(model$layers)
    for (i in seq_len(n)) {
      l <- model$layers[[i]]
      if (!identical(l$type, "dense")) next
      w <- if (!is.null(l$weights_data$weight)) l$weights_data$weight
           else if (!is.null(l$weights$weight)) ggml_backend_tensor_get_data(l$weights$weight)
      if (is.null(w)) next
      out[[as.character(i)]] <- list(w = w, units = as.integer(l$config$units),
                                     label = sprintf("layer %d", i),
                                     is_output = i == n)
    }
  } else {
    out_ids <- vapply(model$outputs, function(o) o$id, character(1))
    nw  <- model[["node_weights"]]       # [[ ]]: $ partially matches node_weights_data
    nwd <- model[["node_weights_data"]]
    for (node in nn_topo_sort(model$outputs)) {
      if (!identical(node$node_type, "dense")) next
      w <- if (!is.null(nwd[[node$id]]$weight)) nwd[[node$id]]$weight
           else if (!is.null(nw[[node$id]]$weight)) ggml_backend_tensor_get_data(nw[[node$id]]$weight)
      if (is.null(w)) next
      nm <- node$config$name %||% node$id
      out[[node$id]] <- list(w = w, units = as.integer(node$config$units),
                             label = sprintf("'%s'", nm),
                             is_output = node$id %in% out_ids)
    }
  }
  out
}

# Upload a dense weight matrix: the stored quantized bytes when the model has
# them for this layer, otherwise the f32 values (the setter converts to f16).
nn_set_dense_weight <- function(tensor, f32_data, q) {
  if (!is.null(q) && !is.null(q$data)) {
    ggml_backend_tensor_set_data(tensor, q$data)
  } else {
    ggml_backend_tensor_set_data(tensor, f32_data)
  }
}

# ggml_load_model(): quantize again from the saved f32 weights. Files of
# format 3 and older carry no weight_type and were never quantized. The
# fallback warning was given when the model was quantized, so not again here.
nn_restore_quant <- function(model, comp) {
  wt <- comp$weight_type %||% "f32"
  if (identical(wt, "f32")) return(model)
  suppressWarnings(ggml_quantize_model(model, wt,
                                       keep_output = comp$keep_output %||% TRUE))
}
