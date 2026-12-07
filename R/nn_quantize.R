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

# ============================================================================
# Accuracy-driven type selection
# ============================================================================

# Candidate types from most to least compressed.
NN_AUTO_QUANT_ORDER <- c("q4_0", "q8_0", "f16")

# Built-in metrics on single-output predictions: list(fn, higher_is_better).
# `loss` follows the model's compiled loss.
nn_auto_metric <- function(metric, model) {
  eps <- 1e-7
  as_mat <- function(y, n) if (is.matrix(y)) y else matrix(y, nrow = n)
  fns <- list(
    mse = function(p, y) mean((p - as_mat(y, nrow(p)))^2),
    mae = function(p, y) mean(abs(p - as_mat(y, nrow(p)))),
    huber = function(p, y) {
      a <- abs(p - as_mat(y, nrow(p)))
      mean(ifelse(a <= 1, 0.5 * a^2, a - 0.5))
    },
    categorical_crossentropy = function(p, y) {
      -mean(rowSums(as_mat(y, nrow(p)) * log(pmax(p, eps))))
    },
    binary_crossentropy = function(p, y) {
      y <- as_mat(y, nrow(p))
      p <- pmin(pmax(p, eps), 1 - eps)
      -mean(y * log(p) + (1 - y) * log(1 - p))
    },
    accuracy = function(p, y) {
      if (ncol(p) == 1L) {
        # one sigmoid unit: threshold at 0.5
        mean((p[, 1L] > 0.5) == (as.numeric(y) > 0.5))
      } else {
        cls <- if (is.matrix(y) && ncol(y) == ncol(p)) max.col(y, "first")
               else as.integer(y)          # 1-based class labels
        mean(max.col(p, "first") == cls)
      }
    })
  alias <- c(crossentropy = "categorical_crossentropy",
             cross_entropy = "categorical_crossentropy",
             mean_squared_error = "mse", mean_absolute_error = "mae",
             huber_loss = "huber", binary_cross_entropy = "binary_crossentropy")
  name <- metric
  if (identical(metric, "loss")) {
    name <- model$compilation$loss
    if (!is.character(name) || length(name) != 1L)
      stop("ggml_quantize_auto(): metric = \"loss\" needs a single compiled ",
           "loss; pass metric as a function(pred, y) for a multi-output model",
           call. = FALSE)
  }
  if (name %in% names(alias)) name <- alias[[name]]
  if (!name %in% names(fns))
    stop("ggml_quantize_auto(): unknown metric \"", metric, "\"; use \"loss\", ",
         "\"accuracy\", \"mse\", \"mae\" or a function(pred, y)", call. = FALSE)
  list(fn = fns[[name]], higher_is_better = identical(name, "accuracy"),
       name = name)
}

# Bytes of the dense weight matrices -- the part quantization changes -- for
# the per-layer types a ggml_quantize_model() call chose.
nn_dense_weight_bytes <- function(dense, quant_types) {
  sum(vapply(dense, function(d) {
    t <- if (d$label %in% names(quant_types)) quant_types[[d$label]] else "f32"
    code <- nn_weight_type_code(t)
    length(d$w) / ggml_blck_size(code) * ggml_type_size(code)
  }, numeric(1)))
}

#' Pick the Smallest Weight Type Within a Metric Tolerance
#'
#' Post-training quantization driven by a metric: tries the weight types of
#' \code{\link{ggml_quantize_model}} on held-out data and returns the model in
#' the most compressed type whose metric stays within \code{tolerance} of the
#' unquantized model. It is a separate step on a trained (or loaded) model, not
#' part of training, so it can be rerun with other tolerances or data without
#' retraining.
#'
#' The baseline is the same model in f32, evaluated on the same \code{x}/\code{y}
#' -- not the training history. Predictions come from
#' \code{\link{ggml_predict}}, which is what applies the quantized weights; the
#' metric is computed from them in R.
#'
#' \strong{Tolerance is absolute}, in the units of the metric: a type passes
#' when its degradation -- \code{baseline - value} if higher is better,
#' \code{value - baseline} otherwise -- is at most \code{tolerance}. For an
#' accuracy, \code{tolerance = 0.01} allows one percentage point; for a loss,
#' scale it to the loss yourself if a relative bound is wanted (e.g.
#' \code{0.02 * baseline}, with the baseline from a first call).
#'
#' \strong{Search order.} \code{search = "first"} (default) tries the types from
#' most to least compressed (\code{q4_0}, \code{q8_0}, \code{f16}) and stops at
#' the first that passes: the cheapest search, and it returns the smallest
#' passing type as long as error grows with fewer bits. That is usual but not
#' guaranteed, so \code{search = "all"} evaluates every type and then picks the
#' most compressed passing one.
#'
#' If no type passes, the f32 model is returned together with a message --
#' not an error -- so a pipeline can carry on. Layers that cannot take a block
#' type (input size not a multiple of 32) stay f32, as in
#' \code{ggml_quantize_model()}; the table counts them instead of warning.
#'
#' A small validation set makes the metric noisy. With fewer than 100 rows,
#' or for \code{"accuracy"} when one sample (\code{1/n}) already exceeds
#' \code{tolerance}, a warning says so.
#'
#' Candidate models share the trained f32 weights and device buffers with
#' \code{model}; only the quantized bytes are per candidate, and each is
#' dropped once evaluated. Every \code{ggml_predict()} call frees its own
#' graph.
#'
#' @param model A compiled, trained \code{ggml_sequential_model} or
#'   \code{ggml_functional_model}.
#' @param x Validation inputs, as for \code{\link{ggml_predict}}.
#' @param y Validation targets, as for \code{\link{ggml_fit}}. For
#'   \code{"accuracy"} also a vector of 1-based class labels.
#' @param tolerance Allowed absolute degradation of the metric (>= 0).
#' @param metric \code{"loss"} (the model's compiled loss, computed from the
#'   predictions), \code{"accuracy"}, \code{"mse"}, \code{"mae"}, or a
#'   \code{function(pred, y)} returning one number. The built-in names need a
#'   single-output model; a function also works for multi-output models, where
#'   \code{pred} is the named list \code{ggml_predict()} returns.
#' @param higher_is_better Direction of the metric. Required for a function
#'   metric; for a built-in name it is known (\code{TRUE} only for
#'   \code{"accuracy"}) and, if given, must agree.
#' @param types Candidate types, any of \code{"q4_0"}, \code{"q8_0"},
#'   \code{"f16"}; tried from most to least compressed whatever the order
#'   given.
#' @param search \code{"first"} or \code{"all"}, see Details.
#' @param keep_output Passed to \code{ggml_quantize_model()}.
#' @param batch_size Batch size for \code{ggml_predict()}.
#' @return A list: \code{model} (the chosen model, or the f32 model when no
#'   type passes), \code{type} (the chosen type, \code{"f32"} if none),
#'   \code{baseline} (the f32 metric) and \code{table}, a data frame with one
#'   row per evaluated type: \code{type}, \code{size_bytes} (bytes of the dense
#'   weight matrices, the part quantization changes), \code{size_ratio}
#'   (against f32), \code{metric}, \code{degradation}, \code{passed} and
#'   \code{f32_layers} (dense layers left in f32). The first row is the f32
#'   baseline.
#' @seealso \code{\link{ggml_quantize_model}}
#' @export
#' @examples
#' \donttest{
#' set.seed(1)
#' x <- matrix(runif(512 * 32), 512, 32)
#' y <- matrix(rowSums(x[, 1:4]), ncol = 1)
#' model <- ggml_model_sequential() |>
#'   ggml_layer_dense(64L, activation = "relu", input_shape = 32L) |>
#'   ggml_layer_dense(64L, activation = "relu") |>
#'   ggml_layer_dense(1L)
#' model <- ggml_compile(model, optimizer = "adam", loss = "mse",
#'                       backend = "cpu")
#' model <- ggml_fit(model, x[1:384, ], y[1:384, , drop = FALSE], epochs = 5L,
#'                   batch_size = 32L, verbose = 0L)
#' res <- ggml_quantize_auto(model, x[385:512, ], y[385:512, , drop = FALSE],
#'                           tolerance = 0.01, metric = "mse")
#' res$type
#' res$table
#' }
ggml_quantize_auto <- function(model, x, y, tolerance, metric = "loss",
                               higher_is_better = NULL,
                               types = c("q4_0", "q8_0", "f16"),
                               search = c("first", "all"),
                               keep_output = TRUE, batch_size = 32L) {
  if (!inherits(model, c("ggml_sequential_model", "ggml_functional_model")))
    stop("ggml_quantize_auto() needs a ggml sequential or functional model",
         call. = FALSE)
  if (!is.numeric(tolerance) || length(tolerance) != 1L || is.na(tolerance) ||
      tolerance < 0)
    stop("'tolerance' must be one number >= 0", call. = FALSE)
  search <- match.arg(search)
  if (!is.character(types) || !length(types) ||
      !all(types %in% NN_AUTO_QUANT_ORDER))
    stop("'types' must be a subset of ",
         paste0('"', NN_AUTO_QUANT_ORDER, '"', collapse = ", "), call. = FALSE)
  types <- NN_AUTO_QUANT_ORDER[NN_AUTO_QUANT_ORDER %in% types]

  if (is.function(metric)) {
    if (!is.logical(higher_is_better) || length(higher_is_better) != 1L ||
        is.na(higher_is_better))
      stop("'higher_is_better' must be TRUE or FALSE for a function metric",
           call. = FALSE)
    m <- list(fn = metric, higher_is_better = higher_is_better,
              name = "custom")
  } else {
    if (!is.character(metric) || length(metric) != 1L)
      stop("'metric' must be a name or a function(pred, y)", call. = FALSE)
    if (length(model$outputs) > 1L)
      stop("ggml_quantize_auto(): built-in metrics need a single-output model; ",
           "pass metric as a function(pred, y)", call. = FALSE)
    m <- nn_auto_metric(metric, model)
    if (!is.null(higher_is_better) && !identical(higher_is_better, m$higher_is_better))
      stop(sprintf("'higher_is_better' = %s contradicts metric \"%s\"",
                   higher_is_better, metric), call. = FALSE)
  }

  eval_metric <- function(mod) {
    v <- m$fn(ggml_predict(mod, x, batch_size = batch_size), y)
    if (!is.numeric(v) || length(v) != 1L || is.na(v))
      stop("ggml_quantize_auto(): the metric must return one number, got ",
           paste(format(v), collapse = " "), call. = FALSE)
    as.numeric(v)
  }

  base_model <- ggml_quantize_model(model, "f32", keep_output = keep_output)
  dense <- nn_quant_dense_weights(base_model)
  if (!length(dense))
    stop("ggml_quantize_auto(): the model has no trained dense weights to ",
         "quantize -- fit it first", call. = FALSE)
  n <- if (is.list(y) && !is.data.frame(y)) NROW(y[[1L]]) else NROW(y)
  if (n < 100L) {
    warning(sprintf("ggml_quantize_auto(): only %d validation rows; the metric ", n),
            "is noisy and the choice may not hold on new data", call. = FALSE)
  } else if (identical(m$name, "accuracy") && 1 / n > tolerance) {
    warning(sprintf(paste0("ggml_quantize_auto(): with %d rows one sample moves ",
                           "accuracy by %.4g, more than tolerance = %.4g"),
                    n, 1 / n, tolerance), call. = FALSE)
  }

  baseline  <- eval_metric(base_model)
  f32_bytes <- nn_dense_weight_bytes(dense, NULL)
  degr <- function(v) if (m$higher_is_better) baseline - v else v - baseline
  rows <- list(data.frame(type = "f32", size_bytes = f32_bytes, size_ratio = 1,
                          metric = baseline, degradation = 0, passed = TRUE,
                          f32_layers = length(dense)))

  chosen <- NULL
  chosen_type <- "f32"
  for (t in types) {
    cand <- withCallingHandlers(
      ggml_quantize_model(model, t, keep_output = keep_output),
      ggmlr_quant_fallback = function(w) invokeRestart("muffleWarning"))
    qt <- cand$compilation$quant_types
    v  <- eval_metric(cand)
    d  <- degr(v)
    ok <- d <= tolerance
    bytes <- nn_dense_weight_bytes(dense, qt)
    rows[[length(rows) + 1L]] <- data.frame(
      type = t, size_bytes = bytes, size_ratio = bytes / f32_bytes,
      metric = v, degradation = d, passed = ok,
      f32_layers = sum(qt == "f32"))
    # Types run from most to least compressed, so the first pass is the
    # smallest passing one; a candidate that is not kept is dropped right away.
    if (ok && is.null(chosen)) {
      chosen <- cand
      chosen_type <- t
      if (identical(search, "first")) break
    }
    rm(cand)
  }

  if (is.null(chosen)) {
    message(sprintf(paste0("ggml_quantize_auto(): no type in {%s} keeps ",
                           "the metric within tolerance = %g of the f32 ",
                           "baseline %.6g; returning the f32 model"),
                    paste(types, collapse = ", "), tolerance, baseline))
    chosen <- base_model
  }
  table <- do.call(rbind, rows)
  rownames(table) <- NULL
  list(model = chosen, type = chosen_type, baseline = baseline, table = table)
}
