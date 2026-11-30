# PCA as a preprocessing step (stage 4 of the parsnip / mlr3 extension):
# recipes::step_ggml_pca() and the mlr3pipelines PipeOp "ggml_pca", on one
# internal implementation.
#
# Fitting reuses the single-cell PCA engine (.ggmlr_pca_gpu, R/sc_contracts.R):
# the covariance multiply runs on the GPU, the eigendecomposition on the CPU.
# Applying the result to new data is a projection, (x - mean) / sd %*% loadings,
# which is small and runs in R. The fitted state is plain R (vectors and a
# matrix), so a prepped recipe / trained pipeline survives saveRDS().
#
# recipes and mlr3pipelines are in Suggests: the step constructor checks for
# recipes, the S3 methods are registered lazily (S3method(recipes::prep, ...)
# in NAMESPACE), and the PipeOp class is built and registered only when
# mlr3pipelines is loaded (.register_mlr3pipelines in R/zzz.R).

# ---- shared core -------------------------------------------------------------

#' Fit PCA on rows x features data
#' @return list(mean, sd, loadings [features x comps], stdev, features, backend)
#' @noRd
.ggmlr_pca_fit <- function(x, num_comp, center = TRUE, scale = FALSE,
                           backend = "auto") {
  x <- as.matrix(x)
  storage.mode(x) <- "double"
  if (anyNA(x))
    stop("PCA: the training data contain missing values; impute them first",
         call. = FALSE)
  num_comp <- as.integer(num_comp)
  if (length(num_comp) != 1L || is.na(num_comp) || num_comp < 1L)
    stop("'num_comp' must be one positive integer", call. = FALSE)
  num_comp <- min(num_comp, ncol(x), nrow(x))

  mu <- if (isTRUE(center)) colMeans(x) else rep(0, ncol(x))
  sdv <- rep(1, ncol(x))
  if (isTRUE(scale)) {
    sdv <- apply(x, 2L, stats::sd)
    if (any(!is.finite(sdv) | sdv == 0))
      stop("PCA: column(s) ", paste(colnames(x)[!is.finite(sdv) | sdv == 0],
                                    collapse = ", "),
           " have zero variance and cannot be scaled", call. = FALSE)
  }
  xs <- sweep(sweep(x, 2L, mu, "-"), 2L, sdv, "/")

  be  <- .ggmlr_resolve_backend(backend)
  res <- .ggmlr_pca_gpu(t(xs), n_components = num_comp, center = FALSE,
                        backend = be)
  L <- res$metadata$loadings
  # Eigenvectors are defined up to sign; fix it (largest |loading| positive) so
  # the same data give the same components on every backend and every run.
  for (j in seq_len(ncol(L))) {
    if (L[which.max(abs(L[, j])), j] < 0) L[, j] <- -L[, j]
  }
  rownames(L) <- colnames(x)
  colnames(L) <- paste0("PC", seq_len(ncol(L)))
  list(mean = stats::setNames(mu, colnames(x)), sd = stats::setNames(sdv, colnames(x)),
       loadings = L, stdev = res$metadata$stdev, features = colnames(x),
       backend = be)
}

#' Project rows x features data with a fitted PCA state
#' @noRd
.ggmlr_pca_project <- function(state, x, prefix = "PC") {
  x <- as.matrix(x)[, state$features, drop = FALSE]
  storage.mode(x) <- "double"
  xs <- sweep(sweep(x, 2L, state$mean, "-"), 2L, state$sd, "/")
  sc <- xs %*% state$loadings
  dimnames(sc) <- list(NULL, paste0(prefix, seq_len(ncol(sc))))
  sc
}

# ---- recipes step --------------------------------------------------------------

#' PCA Signal Extraction on the GPU (recipes step)
#'
#' \code{step_ggml_pca()} creates a specification of a recipe step that
#' replaces numeric columns by their leading principal components. The
#' covariance is computed on the Vulkan GPU when one is available
#' (\code{backend = "auto"}), the eigendecomposition on the CPU. New data are
#' projected with the means, scales and loadings estimated in \code{prep()}.
#'
#' @param recipe A recipe object.
#' @param ... Selector functions choosing the numeric columns (see
#'   \code{recipes::selections}).
#' @param role Role of the new component columns.
#' @param trained Logical, set by \code{prep()}.
#' @param num_comp Number of components to keep (tunable, \code{dials::num_comp()}).
#' @param center,scale Center / scale the columns before the decomposition.
#' @param backend \code{"auto"} (GPU if available), \code{"vulkan"} or \code{"cpu"}.
#' @param prefix Prefix of the new column names (\code{PC1}, \code{PC2}, ...).
#' @param keep_original_cols Keep the selected columns next to the components.
#' @param res The fitted state (set by \code{prep()}).
#' @param columns The selected column names (set by \code{prep()}).
#' @param skip,id Standard recipes step arguments.
#' @return An updated recipe. \code{tidy()} on the step gives the loadings
#'   (\code{terms}, \code{value}, \code{component}, \code{id}).
#' @details Missing values in the training data are an error: impute first.
#'   Component signs are fixed (largest absolute loading positive), so results
#'   are reproducible across runs and backends. The prepped step stores only
#'   plain R vectors and a matrix, so the recipe can be saved with
#'   \code{saveRDS()}.
#' @export
#' @examples
#' \donttest{
#' if (requireNamespace("recipes", quietly = TRUE)) {
#'   rec <- recipes::recipe(mpg ~ ., data = mtcars) |>
#'     step_ggml_pca(recipes::all_numeric_predictors(), num_comp = 3,
#'                   scale = TRUE, backend = "cpu")
#'   head(recipes::bake(recipes::prep(rec), new_data = NULL))
#' }
#' }
step_ggml_pca <- function(recipe, ..., role = "predictor", trained = FALSE,
                          num_comp = 5L, center = TRUE, scale = FALSE,
                          backend = "auto", prefix = "PC",
                          keep_original_cols = FALSE, res = NULL,
                          columns = NULL, skip = FALSE, id = NULL) {
  if (!requireNamespace("recipes", quietly = TRUE))
    stop("step_ggml_pca() needs the 'recipes' package.", call. = FALSE)
  recipes::add_step(recipe, .step_ggml_pca_new(
    terms = rlang::enquos(...), role = role, trained = trained,
    num_comp = num_comp, center = center, scale = scale, backend = backend,
    prefix = prefix, keep_original_cols = keep_original_cols, res = res,
    columns = columns, skip = skip,
    id = id %||% recipes::rand_id("ggml_pca")))
}

.step_ggml_pca_new <- function(terms, role, trained, num_comp, center, scale,
                               backend, prefix, keep_original_cols, res,
                               columns, skip, id) {
  recipes::step(subclass = "ggml_pca", terms = terms, role = role,
                trained = trained, num_comp = num_comp, center = center,
                scale = scale, backend = backend, prefix = prefix,
                keep_original_cols = keep_original_cols, res = res,
                columns = columns, skip = skip, id = id)
}

#' @exportS3Method recipes::prep
prep.step_ggml_pca <- function(x, training, info = NULL, ...) {
  cols <- recipes::recipes_eval_select(x$terms, training, info)
  if (length(cols))
    recipes::check_type(training[, cols], types = c("double", "integer"))
  res <- if (length(cols))
    .ggmlr_pca_fit(training[, cols, drop = FALSE], x$num_comp, x$center,
                   x$scale, x$backend)
  .step_ggml_pca_new(terms = x$terms, role = x$role, trained = TRUE,
                     num_comp = x$num_comp, center = x$center, scale = x$scale,
                     backend = x$backend, prefix = x$prefix,
                     keep_original_cols = x$keep_original_cols, res = res,
                     columns = unname(cols), skip = x$skip, id = x$id)
}

#' @exportS3Method recipes::bake
bake.step_ggml_pca <- function(object, new_data, ...) {
  cols <- object$columns
  recipes::check_new_data(cols, object, new_data)
  if (!length(cols)) return(new_data)
  sc <- .ggmlr_pca_project(object$res, new_data[, cols, drop = FALSE],
                           prefix = object$prefix)
  sc <- tibble::as_tibble(sc)
  sc <- recipes::check_name(sc, new_data, object)
  new_data <- tibble::as_tibble(cbind(new_data, sc))
  recipes::remove_original_cols(new_data, object, cols)
}

#' @export
print.step_ggml_pca <- function(x, width = max(20, options()$width - 35), ...) {
  recipes::print_step(x$columns, x$terms, x$trained,
                      title = "PCA extraction (ggml) with ", width = width)
  invisible(x)
}

#' @exportS3Method generics::tidy
tidy.step_ggml_pca <- function(x, ...) {
  if (recipes::is_trained(x) && !is.null(x$res)) {
    L <- x$res$loadings
    tibble::tibble(terms = rep(rownames(L), ncol(L)), value = as.vector(L),
                   component = rep(colnames(L), each = nrow(L)), id = x$id)
  } else {
    tibble::tibble(terms = recipes::sel2char(x$terms), value = NA_real_,
                   component = NA_character_, id = x$id)
  }
}

#' @exportS3Method generics::tunable
tunable.step_ggml_pca <- function(x, ...) {
  tibble::tibble(name = "num_comp",
                 call_info = list(list(pkg = "dials", fun = "num_comp",
                                       range = c(1L, 4L))),
                 source = "recipe", component = "step_ggml_pca",
                 component_id = x$id)
}

#' @exportS3Method generics::required_pkgs
required_pkgs.step_ggml_pca <- function(x, ...) "ggmlR"

# ---- mlr3pipelines PipeOp ---------------------------------------------------------

# Built lazily (inherits from a Suggests package), registered as "ggml_pca" by
# .register_mlr3pipelines() in R/zzz.R:  po("ggml_pca", num_comp = 3).
.make_PipeOpGGMLPCA <- function() R6::R6Class(
  "PipeOpGGMLPCA",
  inherit = mlr3pipelines::PipeOpTaskPreproc,
  public = list(
    initialize = function(id = "ggml_pca", param_vals = list()) {
      ps <- paradox::ps(
        num_comp = paradox::p_int(lower = 1L, default = 5L, tags = "train"),
        center   = paradox::p_lgl(default = TRUE, tags = "train"),
        scale    = paradox::p_lgl(default = FALSE, tags = "train"),
        backend  = paradox::p_fct(c("auto", "vulkan", "cpu"), default = "auto",
                                  tags = "train")
      )
      ps$values <- list(num_comp = 5L, center = TRUE, scale = FALSE,
                        backend = "auto")
      super$initialize(id, param_set = ps, param_vals = param_vals,
                       feature_types = c("numeric", "integer"))
    }
  ),
  private = list(
    .train_dt = function(dt, levels, target) {
      pv <- self$param_set$get_values(tags = "train")
      st <- .ggmlr_pca_fit(as.matrix(dt), pv$num_comp, pv$center, pv$scale,
                           pv$backend)
      self$state <- st
      .ggmlr_pca_project(st, as.matrix(dt))
    },
    .predict_dt = function(dt, levels) {
      .ggmlr_pca_project(self$state, as.matrix(dt))
    }
  )
)
