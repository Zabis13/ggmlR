# Serving a model over HTTP with plumber.
#
# The router is built around a model that is loaded once, when
# ggml_plumber_api() is called. Requests are validated in R before the model
# sees them: body size, JSON shape, row count, column count against the input
# shape, integer inputs. The validation helpers (nn_api_*) are shared with the
# vetiver integration.

# Inputs of a model as list(name, shape, dtype), in the order ggml_predict()
# takes them.
nn_api_inputs <- function(model) {
  if (inherits(model, "ggml_sequential_model")) {
    return(list(list(
      name  = "x",
      shape = as.integer(model$input_shape),
      dtype = if (nn_seq_takes_indices(model)) "int32" else "float32")))
  }
  lapply(model$inputs, function(inp) list(
    name  = inp$config$name,
    shape = as.integer(inp$config$shape),
    dtype = if (is.null(inp$config$dtype)) "float32" else inp$config$dtype))
}

nn_api_outputs <- function(model) {
  if (inherits(model, "ggml_functional_model")) nn_output_names(model) else "output"
}

# A request-level error: becomes HTTP 400 with the message, never 500.
nn_api_bad_request <- function(msg) {
  stop(structure(class = c("ggml_api_bad_request", "error", "condition"),
                 list(message = msg, call = NULL)))
}

# One input from parsed JSON (rows of numbers) -> what ggml_predict() takes.
# `v`: the value jsonlite gave; `spec`: an element of nn_api_inputs().
nn_api_parse_input <- function(v, spec, max_rows, label) {
  ne <- prod(spec$shape)
  if (!is.matrix(v) || !(is.numeric(v) || is.logical(v) && all(is.na(v))))
    nn_api_bad_request(sprintf(
      "%s must be an array of rows, each an array of %d numbers (use [[...]] for a single row)",
      label, ne))
  if (nrow(v) == 0L)
    nn_api_bad_request(sprintf("%s has no rows", label))
  if (nrow(v) > max_rows)
    nn_api_bad_request(sprintf("%s has %d rows, the limit is %d", label, nrow(v), max_rows))
  if (ncol(v) != ne)
    nn_api_bad_request(sprintf(
      "%s rows have %d values, the model input '%s' needs %d (shape %s)",
      label, ncol(v), spec$name, ne, paste(spec$shape, collapse = "x")))
  if (anyNA(v) || any(!is.finite(v)))
    nn_api_bad_request(sprintf("%s contains null or non-finite values", label))
  storage.mode(v) <- "double"
  if (identical(spec$dtype, "int32")) {
    if (any(v != trunc(v)) || any(abs(v) > .Machine$integer.max))
      nn_api_bad_request(sprintf(
        "%s feeds the int32 input '%s': every value must be a whole number",
        label, spec$name))
    storage.mode(v) <- "integer"
  }
  # A flat row is one sample in R (column-major) order: x[i, , , ] as.vector'd.
  if (length(spec$shape) > 1L) {
    k <- length(spec$shape)
    v <- aperm(array(t(v), dim = c(spec$shape, nrow(v))), c(k + 1L, seq_len(k)))
  }
  v
}

# Parsed request body -> the x argument of ggml_predict().
nn_api_parse_x <- function(model, body, max_rows) {
  specs <- nn_api_inputs(model)
  if (!is.list(body) || is.null(names(body)) || !"x" %in% names(body))
    nn_api_bad_request("the request body must be a JSON object with a field \"x\"")
  x <- body[["x"]]
  if (length(specs) == 1L) {
    x <- nn_api_parse_input(x, specs[[1L]], max_rows, "x")
  } else {
    want <- vapply(specs, `[[`, "", "name")
    if (!is.list(x) || is.data.frame(x) || is.null(names(x)) ||
        !setequal(names(x), want) || anyDuplicated(names(x)))
      nn_api_bad_request(sprintf(
        "this model has %d inputs: \"x\" must be an object with exactly the fields %s",
        length(specs), paste0("\"", want, "\"", collapse = ", ")))
    x <- lapply(specs, function(s)
      nn_api_parse_input(x[[s$name]], s, max_rows, sprintf("x.%s", s$name)))
    n <- vapply(x, function(xi) dim(xi)[1L], 1L)
    if (length(unique(n)) != 1L)
      nn_api_bad_request(sprintf("inputs have different row counts: %s",
                                 paste(sprintf("%s=%d", want, n), collapse = ", ")))
  }
  nn_api_check_vocab(model, x)
  x
}

# Token indices of every int32 input: the range check ggml_predict() does, but
# as a 400 instead of an R error turning into a 500.
nn_api_check_vocab <- function(model, x) {
  xs <- if (is.list(x) && !is.data.frame(x)) x else list(x)
  for (i in seq_along(xs)) {
    vocab <- nn_input_vocab(model, i)
    if (!is.null(vocab))
      tryCatch(nn_check_index_range(xs[[i]], vocab),
               error = function(e) nn_api_bad_request(conditionMessage(e)))
  }
  invisible(NULL)
}

# Model argument -> compiled model, loaded once.
nn_api_resolve_model <- function(model, backend, trusted) {
  if (inherits(model, c("ggml_sequential_model", "ggml_functional_model"))) {
    if (!isTRUE(model$compiled))
      stop("the model must be compiled (ggml_compile()) before serving", call. = FALSE)
    return(model)
  }
  if (is.raw(model))
    return(ggml_unserialize_model(model, backend = backend, trusted = trusted))
  if (is.character(model) && length(model) == 1L && !is.na(model)) {
    if (!file.exists(model)) stop(sprintf("file '%s' does not exist", model), call. = FALSE)
    size <- file.size(model)
    head <- readBin(model, "raw", n = 8L)
    if (identical(head, NN_SER_MAGIC))
      return(ggml_unserialize_model(readBin(model, "raw", n = size),
                                    backend = backend, trusted = trusted))
    if (!isTRUE(trusted))
      stop(sprintf(paste0(
        "'%s' is not a ggml_serialize_model() file; an RDS file from ggml_save_model() ",
        "is read with readRDS(), which can run code -- pass trusted = TRUE only for ",
        "a file you trust"), model), call. = FALSE)
    return(ggml_load_model(model, backend = backend))
  }
  stop("model must be a compiled ggmlR model, a raw vector from ggml_serialize_model(), ",
       "or a file path", call. = FALSE)
}

#' Serve a Model over HTTP with plumber
#'
#' Builds a \pkg{plumber} router around a model. The model is loaded once,
#' when this function is called, and every request is checked before it
#' reaches the model. Start the server with \code{plumber::pr_run()}.
#'
#' @section Endpoints:
#' \describe{
#'   \item{\code{POST /predict}}{Body: \code{{"x": [[...], [...]]}}, one array
#'     per observation, each with \code{prod(input_shape)} numbers. For a
#'     multi-dimensional input a row is one sample in R (column-major) order,
#'     i.e. \code{as.vector(x[i, , , ])}. A functional model with several inputs
#'     takes \code{{"x": {"<input name>": [[...]], ...}}}. Response:
#'     \code{{"pred": [[...], ...]}}; for a model with several outputs
#'     \code{pred} is an object keyed by output name. Inputs created with
#'     \code{dtype = "int32"} (and sequential models starting with an
#'     embedding) accept whole numbers only.}
#'   \item{\code{GET /health}}{200 with \code{{"status": "ok"}} when the model
#'     is loaded and compiled, 503 otherwise.}
#'   \item{\code{GET /metadata}}{Input names, shapes and dtypes, output names,
#'     the ggmlR version and the weight type.}
#' }
#' Invalid requests get 400 with \code{{"error": "..."}}, an oversized body 413;
#' 500 means the model itself failed.
#'
#' @section Security and deployment:
#' The router has \strong{no authentication and no TLS}. Run it behind a
#' reverse proxy (nginx, Caddy, Posit Connect, ...) that handles both, and bind
#' it to \code{127.0.0.1} unless the network is trusted.
#'
#' \code{max_body_bytes} is checked by the endpoint after the body has been
#' read. To refuse an oversized request from its \code{Content-Length} header,
#' before the body is read, also set plumber's own limit when starting the
#' server: \code{plumber::options_plumber(maxRequestSize = ...)}, and limit the
#' body size at the proxy.
#'
#' An R process serves one request at a time. Scale by running several
#' processes behind the proxy or a load balancer; each loads its own copy of
#' the model (on a GPU, each holds the weights in VRAM).
#'
#' Load models only from sources you trust: a file path that is not a
#' \code{ggml_serialize_model()} file, or a serialized model with custom
#' layers, needs \code{trusted = TRUE}, which can run code (see
#' \code{\link{ggml_unserialize_model}}).
#'
#' @param model A compiled model, a raw vector from
#'   \code{\link{ggml_serialize_model}}, or a path to a file holding either such
#'   bytes (\code{writeBin()}) or a \code{\link{ggml_save_model}} RDS file
#'   (the latter only with \code{trusted = TRUE}).
#' @param backend Backend for a model given as bytes or a path:
#'   \code{"auto"}, \code{"cpu"} or \code{"vulkan"}. Ignored for a model object.
#' @param max_rows Most observations in one request (default 10000).
#' @param max_body_bytes Largest request body in bytes (default 10 MB).
#' @param batch_size Batch size for \code{\link{ggml_predict}}.
#' @param trusted Allow loading paths that may run code: an RDS file, or a
#'   serialized model with custom layers. Default \code{FALSE}.
#' @return A \code{plumber} router (class \code{Plumber}).
#' @seealso \code{\link{ggml_serialize_model}}
#' @examples
#' \donttest{
#' if (requireNamespace("plumber", quietly = TRUE)) {
#'   m <- ggml_model_sequential() |>
#'     ggml_layer_dense(8L, activation = "relu", input_shape = 4L) |>
#'     ggml_layer_dense(1L)
#'   m <- ggml_compile(m, backend = "cpu")
#'   api <- ggml_plumber_api(m)
#'   # plumber::pr_run(api, host = "127.0.0.1", port = 8000)
#'   # then POST {"x": [[1, 2, 3, 4]]} to http://127.0.0.1:8000/predict
#' }
#' }
#' @export
ggml_plumber_api <- function(model, backend = "auto", max_rows = 10000L,
                             max_body_bytes = 10 * 1024^2, batch_size = 32L,
                             trusted = FALSE) {
  if (!requireNamespace("plumber", quietly = TRUE) ||
      !requireNamespace("jsonlite", quietly = TRUE))
    stop("ggml_plumber_api() needs the 'plumber' and 'jsonlite' packages", call. = FALSE)
  stopifnot(is.numeric(max_rows), length(max_rows) == 1L, max_rows >= 1,
            is.numeric(max_body_bytes), length(max_body_bytes) == 1L, max_body_bytes >= 1)
  max_rows <- as.integer(max_rows)

  model <- nn_api_resolve_model(model, backend, trusted)
  inputs <- nn_api_inputs(model)
  outputs <- nn_api_outputs(model)
  multi_out <- inherits(model, "ggml_functional_model") && length(outputs) > 1L

  fail <- function(res, status, msg) {
    res$status <- status
    list(error = msg)
  }

  predict_handler <- function(req, res) {
    body <- req$bodyRaw
    if (length(body) > max_body_bytes)
      return(fail(res, 413L, sprintf("request body is %d bytes, the limit is %.0f",
                                     length(body), max_body_bytes)))
    if (length(body) == 0L)
      return(fail(res, 400L, "empty request body"))
    parsed <- tryCatch(
      jsonlite::fromJSON(rawToChar(body), simplifyVector = TRUE),
      error = function(e) structure(list(conditionMessage(e)), class = "nn_api_json_error"))
    if (inherits(parsed, "nn_api_json_error"))
      return(fail(res, 400L, paste("invalid JSON:", parsed[[1L]])))
    x <- tryCatch(nn_api_parse_x(model, parsed, max_rows),
                  ggml_api_bad_request = function(e) e)
    if (inherits(x, "ggml_api_bad_request"))
      return(fail(res, 400L, conditionMessage(x)))
    pred <- tryCatch(ggml_predict(model, x, batch_size = batch_size),
                     error = function(e) e)
    if (inherits(pred, "error"))
      return(fail(res, 500L, paste("prediction failed:", conditionMessage(pred))))
    if (multi_out) pred <- lapply(pred, unclass)
    list(pred = unclass(pred))
  }

  health_handler <- function(res) {
    ok <- !is.null(model) && isTRUE(model$compiled) && !is.null(model$compilation)
    if (!ok) return(fail(res, 503L, "model not loaded"))
    list(status = "ok")
  }

  metadata <- list(
    inputs = lapply(inputs, function(s) list(name = s$name, shape = I(s$shape),
                                             dtype = s$dtype)),
    outputs = I(outputs),
    model_class = class(model)[1L],
    weight_type = if (is.null(model$compilation$weight_type)) "f32"
                  else model$compilation$weight_type,
    ggmlR_version = as.character(utils::packageVersion("ggmlR")))

  json <- plumber::serializer_unboxed_json(digits = NA)
  pr <- plumber::pr()
  pr <- plumber::pr_post(pr, "/predict", predict_handler,
                         parsers = character(0), serializer = json)
  pr <- plumber::pr_get(pr, "/health", health_handler, serializer = json)
  pr <- plumber::pr_get(pr, "/metadata", function() metadata, serializer = json)
  pr
}
