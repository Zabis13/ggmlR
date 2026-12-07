# vetiver and bundle support.
#
# bundle(): a model is stored as ggml_serialize_model() bytes and restored by
# ggml_unserialize_model() -- the safe codec, no code execution, any backend.
# vetiver: the prototype is built from the input shapes (or from user data),
# requests are checked with the same helpers as ggml_plumber_api(), and the
# predictions follow the tidymodels .pred conventions.
#
# All generics live in Suggests packages; the methods are registered lazily
# through S3method(pkg::generic, class) in NAMESPACE.

# Default prototype column names, in input order. One input: x1..xN; several
# inputs: <input>_x1..<input>_xN. The j-th column of an input is element j of
# one sample in R column-major order, as.vector(x[i, , , ]).
nn_vet_columns <- function(model) {
  specs <- nn_api_inputs(model)
  if (length(specs) == 1L) return(paste0("x", seq_len(prod(specs[[1L]]$shape))))
  unlist(lapply(specs, function(s) paste0(s$name, "_x", seq_len(prod(s$shape)))))
}

# Which input each prototype column feeds (by position).
nn_vet_column_input <- function(model) {
  specs <- nn_api_inputs(model)
  rep(seq_along(specs), vapply(specs, function(s) as.integer(prod(s$shape)), 1L))
}

nn_vet_check_prototype <- function(model, df) {
  if (!is.data.frame(df))
    stop("prototype_data must be a data frame", call. = FALSE)
  want <- length(nn_vet_column_input(model))
  if (ncol(df) != want)
    stop(sprintf(paste0(
      "prototype_data has %d columns, the model takes %d values per observation ",
      "(%s); columns map to the inputs by position, each input in R ",
      "column-major order"),
      ncol(df), want,
      paste(vapply(nn_api_inputs(model), function(s)
        sprintf("%s: %s", s$name, paste(s$shape, collapse = "x")), ""),
        collapse = ", ")), call. = FALSE)
  num <- vapply(df, is.numeric, NA)
  if (!all(num))
    stop("prototype_data columns must be numeric; not numeric: ",
         paste(names(df)[!num], collapse = ", "), call. = FALSE)
  specs <- nn_api_inputs(model)
  owner <- nn_vet_column_input(model)
  for (j in seq_along(df)) {
    if (identical(specs[[owner[j]]]$dtype, "int32")) {
      v <- df[[j]]
      if (any(v != trunc(v), na.rm = TRUE))
        stop(sprintf("prototype_data column '%s' feeds the int32 input '%s' but holds fractions",
                     names(df)[j], specs[[owner[j]]]$name), call. = FALSE)
    }
  }
  invisible(df)
}

# Request data frame -> the x argument of ggml_predict(), checked.
nn_vet_to_x <- function(model, nd, max_rows) {
  if (!is.data.frame(nd))
    nn_api_bad_request("the request body must be an array of row objects")
  owner <- nn_vet_column_input(model)
  if (ncol(nd) != length(owner))
    nn_api_bad_request(sprintf("the request has %d columns, the model needs %d",
                               ncol(nd), length(owner)))
  num <- vapply(nd, function(v) is.numeric(v) || all(is.na(v)), NA)
  if (!all(num))
    nn_api_bad_request(paste("columns must be numeric; not numeric:",
                             paste(names(nd)[!num], collapse = ", ")))
  specs <- nn_api_inputs(model)
  xs <- lapply(seq_along(specs), function(i) {
    m <- as.matrix(nd[, owner == i, drop = FALSE])
    dimnames(m) <- NULL
    label <- if (length(specs) == 1L) "the request" else
      sprintf("the columns of input '%s'", specs[[i]]$name)
    nn_api_parse_input(m, specs[[i]], max_rows, label)
  })
  x <- if (length(specs) == 1L) xs[[1L]] else xs
  nn_api_check_vocab(model, x)
  x
}

# ggml_predict() result -> tidymodels-style tibble, one row per request row.
nn_vet_format <- function(pred, type, levels, outputs) {
  as_cols <- function(m, stem) {
    m <- as.matrix(m)
    if (ncol(m) == 1L) stats::setNames(list(as.vector(m)), stem)
    else stats::setNames(lapply(seq_len(ncol(m)), function(j) m[, j]),
                         paste0(stem, "_", seq_len(ncol(m))))
  }
  if (type == "numeric") {
    cols <- if (is.list(pred) && !is.matrix(pred))
      unlist(lapply(seq_along(pred), function(h)
        as_cols(pred[[h]], paste0(".pred_", outputs[h]))), recursive = FALSE)
    else as_cols(pred, ".pred")
    return(tibble::as_tibble(cols))
  }
  m <- as.matrix(pred)
  prob <- if (ncol(m) == 1L) cbind(1 - m[, 1L], m[, 1L]) else m
  colnames(prob) <- paste0(".pred_", levels)
  if (type == "prob") return(tibble::as_tibble(as.data.frame(prob, check.names = FALSE)))
  tibble::tibble(.pred_class = factor(levels[max.col(prob, ties.method = "first")],
                                      levels = levels))
}

nn_vet_class_levels <- function(vetiver_model) {
  lv <- vetiver_model$metadata$user$ggmlR_class_levels
  if (is.null(lv)) NULL else as.character(unlist(lv))
}

# ---- bundle -----------------------------------------------------------------

nn_bundle <- function(x, allow_code = FALSE, ...) {
  if (...length())
    stop("bundle() for a ggmlR model takes no arguments besides allow_code",
         call. = FALSE)
  bytes <- tryCatch(
    ggml_serialize_model(x, allow_code = allow_code),
    error = function(e) stop(conditionMessage(e), "\nbundle(): either build the ",
      "model from built-in layers only, or -- for a model whose source you ",
      "trust -- call bundle(model, allow_code = TRUE); unbundle() of that ",
      "bundle runs the stored R code.", call. = FALSE))
  trusted <- isTRUE(allow_code)
  bundle::bundle_constr(
    object = bytes,
    situate = bundle::situate_constr(function(object)
      ggmlR::ggml_unserialize_model(
        object, backend = getOption("ggmlR.bundle_backend", "auto"),
        trusted = !!trusted)),
    desc_class = class(x)[1L])
}

#' @rdname ggml_vetiver_model
#' @param x A ggmlR model.
#' @param allow_code For \code{bundle()}: store a model with custom layers
#'   (its R functions); \code{unbundle()} then runs that code. Default
#'   \code{FALSE}: such a model is refused with the layer named.
#' @exportS3Method bundle::bundle
bundle.ggml_sequential_model <- nn_bundle

#' @rdname ggml_vetiver_model
#' @exportS3Method bundle::bundle
bundle.ggml_functional_model <- nn_bundle

# ---- vetiver methods --------------------------------------------------------

nn_vet_ptype <- function(model, ...) {
  dots <- list(...)
  pd <- dots$prototype_data
  if (!is.null(pd)) {
    nn_vet_check_prototype(model, pd)
    return(tibble::as_tibble(pd[0L, , drop = FALSE]))
  }
  specs <- nn_api_inputs(model)
  owner <- nn_vet_column_input(model)
  cols <- lapply(owner, function(i)
    if (identical(specs[[i]]$dtype, "int32")) integer() else double())
  tibble::as_tibble(stats::setNames(cols, nn_vet_columns(model)))
}

nn_vet_description <- function(model) {
  if (inherits(model, "ggml_sequential_model"))
    sprintf("A ggmlR sequential model with %d layers", length(model$layers))
  else sprintf("A ggmlR functional model with %d input(s) and %d output(s)",
               length(model$inputs), length(model$outputs))
}

nn_vet_meta <- function(model, metadata) {
  vetiver::vetiver_meta(metadata, required_pkgs = "ggmlR")
}

nn_vet_prepare <- function(model) bundle::bundle(model)

nn_vet_startup <- function(vetiver_model) {
  requireNamespace("ggmlR", quietly = TRUE)
  invisible(NULL)
}

nn_vet_handler <- function(vetiver_model, type = NULL, max_rows = 10000L,
                           batch_size = 32L, ...) {
  force(vetiver_model)
  model <- vetiver_model$model
  levels <- nn_vet_class_levels(vetiver_model)
  type <- if (is.null(type)) (if (is.null(levels)) "numeric" else "class") else
    match.arg(type, c("numeric", "class", "prob"))
  if (type != "numeric" && is.null(levels))
    stop(sprintf("type = '%s' needs class levels: ggml_vetiver_model(class_levels = ...)",
                 type), call. = FALSE)
  outputs <- nn_api_outputs(model)
  max_rows <- as.integer(max_rows)
  function(req, res) {
    nd <- req$body
    if (is.null(nd) || length(nd) == 0L) {
      res$status <- 400L
      return(list(error = "empty request body"))
    }
    x <- tryCatch({
      if (!is.data.frame(nd))
        nn_api_bad_request("the request body must be an array of row objects")
      proto <- vetiver_model$prototype
      if (!is.null(proto)) {
        nd <- tryCatch(vetiver::vetiver_type_convert(nd, proto),
                       error = function(e) nn_api_bad_request(conditionMessage(e)))
        nd <- nd[, names(proto), drop = FALSE]
      }
      nn_vet_to_x(model, nd, max_rows)
    }, ggml_api_bad_request = function(e) e)
    if (inherits(x, "ggml_api_bad_request")) {
      res$status <- 400L
      return(list(error = conditionMessage(x)))
    }
    pred <- ggml_predict(model, x, batch_size = batch_size)
    # Full precision: the serializer vetiver installs rounds to 4 digits, so
    # the body is written here and the response returned, which skips it.
    res$setHeader("Content-Type", "application/json")
    res$body <- as.character(jsonlite::toJSON(
      nn_vet_format(pred, type, levels, outputs), digits = NA,
      dataframe = "rows", factor = "string", na = "null"))
    res
  }
}

#' @rdname ggml_vetiver_model
#' @param model A compiled ggmlR model (or, for the vetiver methods, the model
#'   inside a \code{vetiver_model}).
#' @param ... Passed on: to \code{vetiver::vetiver_model()} from
#'   \code{ggml_vetiver_model()}; unused by the methods.
#' @exportS3Method vetiver::vetiver_ptype
vetiver_ptype.ggml_sequential_model <- nn_vet_ptype
#' @rdname ggml_vetiver_model
#' @exportS3Method vetiver::vetiver_ptype
vetiver_ptype.ggml_functional_model <- nn_vet_ptype
#' @rdname ggml_vetiver_model
#' @exportS3Method vetiver::vetiver_create_description
vetiver_create_description.ggml_sequential_model <- nn_vet_description
#' @rdname ggml_vetiver_model
#' @exportS3Method vetiver::vetiver_create_description
vetiver_create_description.ggml_functional_model <- nn_vet_description
#' @rdname ggml_vetiver_model
#' @param metadata A list of user metadata.
#' @exportS3Method vetiver::vetiver_create_meta
vetiver_create_meta.ggml_sequential_model <- nn_vet_meta
#' @rdname ggml_vetiver_model
#' @exportS3Method vetiver::vetiver_create_meta
vetiver_create_meta.ggml_functional_model <- nn_vet_meta
#' @rdname ggml_vetiver_model
#' @exportS3Method vetiver::vetiver_prepare_model
vetiver_prepare_model.ggml_sequential_model <- nn_vet_prepare
#' @rdname ggml_vetiver_model
#' @exportS3Method vetiver::vetiver_prepare_model
vetiver_prepare_model.ggml_functional_model <- nn_vet_prepare
#' @rdname ggml_vetiver_model
#' @param vetiver_model A \code{vetiver_model} object.
#' @exportS3Method vetiver::handler_startup
handler_startup.ggml_sequential_model <- nn_vet_startup
#' @rdname ggml_vetiver_model
#' @exportS3Method vetiver::handler_startup
handler_startup.ggml_functional_model <- nn_vet_startup
#' @rdname ggml_vetiver_model
#' @param type Prediction type: \code{"numeric"} (default without class
#'   levels), \code{"class"} (default with them) or \code{"prob"}. Passed via
#'   \code{vetiver::vetiver_api(..., type = )}.
#' @param max_rows Most observations in one request (default 10000).
#' @param batch_size Batch size for \code{\link{ggml_predict}}.
#' @exportS3Method vetiver::handler_predict
handler_predict.ggml_sequential_model <- nn_vet_handler
#' @rdname ggml_vetiver_model
#' @exportS3Method vetiver::handler_predict
handler_predict.ggml_functional_model <- nn_vet_handler

#' Deploy a Model with vetiver
#'
#' Wraps a compiled ggmlR model in a \code{vetiver_model} so it can be
#' versioned with \pkg{pins} and served with \code{vetiver::vetiver_api()}.
#' Calling \code{vetiver::vetiver_model()} directly works too; this function
#' adds class levels for a classifier and checks them against the model.
#'
#' @section Storage (bundle):
#' The model is stored with \code{bundle::bundle()}, which holds the bytes of
#' \code{\link{ggml_serialize_model}} and restores them with
#' \code{\link{ggml_unserialize_model}}: the safe format, no code run on load,
#' on the backend in \code{getOption("ggmlR.bundle_backend", "auto")} (\code{unbundle()} takes
#' no arguments; \code{"auto"}: a model trained on a GPU loads on a
#' CPU-only server). A model with custom layers is refused with the layer
#' named, unless \code{bundle(model, allow_code = TRUE)}. Note that pins
#' itself reads a pin with \code{readRDS()}: read pins only from boards you
#' trust.
#'
#' @section Prototype and request columns:
#' vetiver sends each request as a data frame whose columns follow the
#' prototype. By default the prototype is built from the input shapes:
#' one input gives columns \code{x1..xN} with \code{N = prod(input_shape)};
#' several inputs give \code{<input>_x1..<input>_xN} per input, in input
#' order. Column \code{j} of an input is element \code{j} of one sample in
#' \strong{R column-major order}, \code{as.vector(x[i, , , ])}: for an image
#' of shape \code{c(H, W, C)} the row index varies fastest, then the column,
#' then the channel. Getting this order wrong does not fail -- it gives wrong
#' predictions. Columns are double, or integer for an \code{int32} input
#' (whole numbers are enforced). Pass \code{prototype_data} (a data frame with
#' your own column names) to name the columns; its column count is checked
#' against the input shapes, and the columns map to the inputs by position.
#'
#' One column per value is meant for tabular inputs. An image or a long
#' sequence becomes thousands of columns (3072 for a 32x32x3 image) and a
#' large JSON request; for such models \code{\link{ggml_plumber_api}}, which
#' takes rows as arrays, is the better fit.
#'
#' @section Predictions:
#' One row per request row, in the same order, tidymodels conventions:
#' \itemize{
#'   \item regression: \code{.pred}, or \code{.pred_1..k} for \code{k}
#'     outputs of one head;
#'   \item several heads (functional model): \code{.pred_<head>}, or
#'     \code{.pred_<head>_<j>} for a head with several values; head names
#'     as in \code{\link{ggml_predict}};
#'   \item classification (\code{class_levels} given): \code{.pred_class}
#'     (a factor) by default; \code{vetiver_api(..., type = "prob")} gives
#'     \code{.pred_<level>} per class. The model must output one probability
#'     per class (softmax), or a single probability (sigmoid) taken as the
#'     probability of the \emph{second} level, as for \code{glm()}.
#' }
#' Invalid requests get HTTP 400 with a message. Body size is limited by
#' plumber: \code{plumber::options_plumber(maxRequestSize = ...)}.
#'
#' @param model_name Name of the model (the pin name).
#' @param class_levels For a classifier: the class labels, in the order of the
#'   model's output columns. \code{NULL} (default) serves numeric predictions.
#' @param prototype_data Optional data frame giving the request column names
#'   (at least zero rows of training features).
#' @return \code{ggml_vetiver_model()}: a \code{vetiver_model}.
#' @seealso \code{\link{ggml_plumber_api}}, \code{\link{ggml_serialize_model}}
#' @examples
#' \donttest{
#' if (requireNamespace("vetiver", quietly = TRUE) &&
#'     requireNamespace("bundle", quietly = TRUE) &&
#'     requireNamespace("pins", quietly = TRUE)) {
#'   m <- ggml_model_sequential() |>
#'     ggml_layer_dense(8L, activation = "relu", input_shape = 4L) |>
#'     ggml_layer_dense(3L, activation = "softmax")
#'   m <- ggml_compile(m, loss = "categorical_crossentropy", backend = "cpu")
#'   v <- ggml_vetiver_model(m, "iris_mlp",
#'                           class_levels = c("setosa", "versicolor", "virginica"),
#'                           prototype_data = iris[0, 1:4])
#'   board <- pins::board_temp()
#'   vetiver::vetiver_pin_write(board, v)
#'   v2 <- vetiver::vetiver_pin_read(board, "iris_mlp")
#'   # api <- vetiver::vetiver_api(plumber::pr(), v2)
#' }
#' }
#' @export
ggml_vetiver_model <- function(model, model_name, ..., class_levels = NULL,
                               prototype_data = NULL, metadata = list()) {
  for (p in c("vetiver", "bundle", "tibble"))
    if (!requireNamespace(p, quietly = TRUE))
      stop(sprintf("ggml_vetiver_model() needs the '%s' package", p), call. = FALSE)
  if (!inherits(model, c("ggml_sequential_model", "ggml_functional_model")) ||
      !isTRUE(model$compiled))
    stop("model must be a compiled ggmlR model", call. = FALSE)
  if (!is.null(class_levels)) {
    class_levels <- as.character(class_levels)
    if (length(class_levels) < 2L || anyNA(class_levels) ||
        anyDuplicated(class_levels) || !all(nzchar(class_levels)))
      stop("class_levels must be at least two distinct, non-empty labels", call. = FALSE)
    if (length(nn_api_outputs(model)) != 1L)
      stop("class_levels needs a model with a single output", call. = FALSE)
    # The width of the output, from one prediction on a zero row.
    specs <- nn_api_inputs(model)
    zero <- lapply(specs, function(s) {
      z <- matrix(if (identical(s$dtype, "int32")) 0L else 0, 1L, prod(s$shape))
      nn_api_parse_input(z, s, 1L, "x")
    })
    k <- ncol(as.matrix(ggml_predict(model, if (length(zero) == 1L) zero[[1L]] else zero)))
    if (!(k == length(class_levels) || k == 1L && length(class_levels) == 2L))
      stop(sprintf(paste0("the model outputs %d value(s) per observation but %d ",
                          "class levels were given (a single output needs exactly 2)"),
                   k, length(class_levels)), call. = FALSE)
    metadata$ggmlR_class_levels <- class_levels
  }
  if (!is.null(prototype_data)) nn_vet_check_prototype(model, prototype_data)
  vetiver::vetiver_model(model, model_name, ..., metadata = metadata,
                         prototype_data = prototype_data)
}
