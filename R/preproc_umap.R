# UMAP as a preprocessing step (stage 4 of the parsnip / mlr3 extension):
# recipes::step_ggml_umap() and the mlr3pipelines PipeOp "ggml_umap", on one
# internal implementation.
#
# Fit: the single-cell UMAP engine (.ggmlr_umap_gpu, R/sc_umap.R) -- kNN graph,
# fuzzy simplicial set, spectral init, SGD layout; any number of components
# (the C SGD is dimension-generic; the GPU SGD shader is 2-D only).
#
# New data (uwot-style transform): each new point's nearest training points,
# their fuzzy membership weights (the same smoothing as the fit), an initial
# position at the weighted mean of their embeddings, then a short optimisation
# in which only the new points move -- attraction to their training neighbours,
# repulsion from sampled training points. The update is synchronous and
# vectorised over all new points (not uwot's per-edge sequential order).
#
# State: the training data and their embedding are kept (the transform needs
# them), so the state grows with the training set -- documented.
# Determinism: the fit uses fixed internal seeds; the transform draws its
# negative samples from a local RNG stream seeded by `seed`, leaving the
# caller's RNG untouched, so bake() twice on the same data gives the same result.

# ---- distances: new points x training points -----------------------------------

#' Squared euclidean distances between the rows of Q and R (CPU)
#'
#' |q|^2 + |r|^2 - 2 q r^T. A GPU variant through mul_mat (f32 tiles) was
#' measured slower than this on every size tried -- 0.68-0.93x at 500x2000 up
#' to 2000x50000, p 20-100 (RX 9070, 2026-12-01): the n_q x n_r matrix has to
#' come back to R. The GPU path is the fused kernel in .ggmlr_umap_knnx_gpu,
#' which returns only the k neighbours.
#' @noRd
.ggmlr_cross_sqdist <- function(Q, R) {
  D2 <- outer(rowSums(Q * Q), rowSums(R * R), "+") - 2 * tcrossprod(Q, R)
  D2[D2 < 0] <- 0
  D2
}

#' k nearest reference rows of each query row on the GPU
#'
#' knn_tiled.comp in query mode: honest-f32 distances with a fused per-row
#' top-k, so only n_q x k indices and distances leave the device. NULL (the
#' caller then uses the CPU) without a Vulkan device, or beyond the kernel's
#' limits (k <= 32, dims <= 64).
#' @noRd
.ggmlr_umap_knnx_gpu <- function(Q, R, k) {
  if (k < 1L || k > .GGMLR_KNN_GPU_MAX_K || ncol(Q) > 64L) return(NULL)
  orig <- ag_default_device()
  on.exit(tryCatch(ag_device(orig), error = function(e) NULL), add = TRUE)
  ok <- tryCatch({ ag_device("gpu"); TRUE }, error = function(e) FALSE)
  if (!ok) return(NULL)
  backend <- .ag_device_state$backend
  if (is.null(backend) || !ggml_vulkan_is_backend(backend)) return(NULL)
  res <- tryCatch(
    .Call("R_ggml_knnx_f32", backend, as.double(t(R)), as.double(t(Q)),
          as.integer(nrow(R)), as.integer(nrow(Q)), as.integer(ncol(Q)),
          as.integer(k), PACKAGE = "ggmlR"),
    error = function(e) NULL)
  if (is.null(res) || anyNA(res$idx)) return(NULL)
  list(idx = res$idx, dist = res$dist, backend = "vulkan")
}

#' k nearest training points of each new point
#' @return list(idx [nq x k], dist [nq x k], backend), sorted by distance
#' @noRd
.ggmlr_umap_knnx <- function(Q, R, k, backend = "cpu", chunk_cells = 4e6) {
  if (identical(backend, "vulkan")) {
    g <- .ggmlr_umap_knnx_gpu(Q, R, k)
    if (!is.null(g)) return(g)
  }
  nq <- nrow(Q); nr <- nrow(R)
  idx  <- matrix(0L, nq, k)
  dist <- matrix(0, nq, k)
  step <- max(1L, as.integer(chunk_cells %/% nr))
  for (s in seq.int(1L, nq, by = step)) {
    rows <- s:min(nq, s + step - 1L)
    D2 <- .ggmlr_cross_sqdist(Q[rows, , drop = FALSE], R)
    for (r in seq_along(rows)) {
      o <- order(D2[r, ])[seq_len(k)]
      idx[rows[r], ]  <- o
      dist[rows[r], ] <- sqrt(D2[r, o])
    }
  }
  list(idx = idx, dist = dist, backend = "cpu")
}

# Fuzzy membership weights of k-NN distances: per row rho (nearest distance)
# and sigma from the same bisection as the fit (.ggmlr_umap_fuzzy_graph), so
# that sum_j exp(-(d_j - rho) / sigma) = log2(k).
.ggmlr_umap_memberships <- function(dist) {
  k <- ncol(dist)
  target <- log2(k)
  rho <- dist[, 1]
  W <- dist
  for (i in seq_len(nrow(dist))) {
    d <- pmax(dist[i, ] - rho[i], 0)
    lo <- 0; hi <- Inf; mid <- 1
    for (it in seq_len(64)) {
      psum <- sum(exp(-d / mid))
      if (abs(psum - target) < 1e-5) break
      if (psum > target) { hi <- mid; mid <- (lo + hi) / 2 }
      else { lo <- mid; mid <- if (is.infinite(hi)) mid * 2 else (lo + hi) / 2 }
    }
    W[i, ] <- exp(-d / mid)
  }
  W
}

# ---- shared core -----------------------------------------------------------------

.ggmlr_umap_step_defaults <- list(
  num_comp = 2L, neighbors = 15L, min_dist = 0.1, epochs = 200L,
  transform_epochs = 30L, backend = "auto", seed = 42L
)

.ggmlr_umap_opts <- function(opts) {
  for (nm in names(.ggmlr_umap_step_defaults))
    if (is.null(opts[[nm]])) opts[nm] <- list(.ggmlr_umap_step_defaults[[nm]])
  opts
}

#' Fit UMAP on rows x features data
#' @return state: list(x, embedding, a, b, neighbors, opts, features, backend)
#' @noRd
.ggmlr_umap_fit <- function(x, opts) {
  opts <- .ggmlr_umap_opts(opts)
  x <- as.matrix(x)
  storage.mode(x) <- "double"
  if (anyNA(x))
    stop("UMAP: the training data contain missing values; impute them first",
         call. = FALSE)
  n <- nrow(x)
  if (n < 3L) stop("UMAP needs at least 3 training rows", call. = FALSE)
  num_comp  <- as.integer(opts[["num_comp"]])
  neighbors <- as.integer(min(opts[["neighbors"]], n - 1L))
  if (length(num_comp) != 1L || is.na(num_comp) || num_comp < 1L)
    stop("'num_comp' must be one positive integer", call. = FALSE)
  be <- .ggmlr_resolve_backend(opts[["backend"]])
  res <- .ggmlr_umap_gpu(t(x), n_components = num_comp, n_neighbors = neighbors,
                         min_dist = opts[["min_dist"]],
                         n_epochs = as.integer(opts[["epochs"]]), backend = be)
  Y <- unname(res$embedding)
  list(x = unname(x), embedding = Y, a = res$metadata$a, b = res$metadata$b,
       neighbors = neighbors, opts = opts, features = colnames(x), backend = be)
}

#' Place new points in a fitted UMAP embedding (training points fixed)
#' @noRd
.ggmlr_umap_transform <- function(state, newx, prefix = "UMAP") {
  newx <- as.matrix(newx)
  if (!is.null(state$features)) newx <- newx[, state$features, drop = FALSE]
  storage.mode(newx) <- "double"
  if (anyNA(newx)) stop("UMAP: new data contain missing values", call. = FALSE)
  Ytr <- state$embedding
  d   <- ncol(Ytr)
  k   <- state$neighbors
  a   <- state$a; b <- state$b
  nq  <- nrow(newx); nr <- nrow(Ytr)
  opts <- state$opts

  kn <- .ggmlr_umap_knnx(newx, state$x, k, backend = state$backend)
  W  <- .ggmlr_umap_memberships(kn$dist)              # nq x k, max per row 1

  # initial position: membership-weighted mean of the neighbours' embeddings
  Y <- matrix(0, nq, d)
  for (j in seq_len(k)) Y <- Y + W[, j] * Ytr[kn$idx[, j], , drop = FALSE]
  Y <- Y / rowSums(W)

  # local RNG stream: reproducible, caller's .Random.seed untouched
  old <- if (exists(".Random.seed", .GlobalEnv)) get(".Random.seed", .GlobalEnv)
  on.exit(if (is.null(old)) rm(".Random.seed", envir = .GlobalEnv)
          else assign(".Random.seed", old, envir = .GlobalEnv), add = TRUE)
  set.seed(as.integer(opts[["seed"]]))

  n_ep  <- as.integer(opts[["transform_epochs"]])
  n_neg <- 5L
  alpha0 <- 0.25                                     # uwot: learning rate / 4
  eps <- 1e-3
  clampg <- function(g) pmax(pmin(g, 4), -4)
  for (ep in seq_len(n_ep)) {
    alpha <- alpha0 * (1 - (ep - 1) / n_ep)
    G <- matrix(0, nq, d)
    for (j in seq_len(k)) {
      # attraction to training neighbour j, weighted by its membership
      dy <- Y - Ytr[kn$idx[, j], , drop = FALSE]
      d2 <- rowSums(dy * dy)
      coef <- ifelse(d2 > 0, (-2 * a * b * d2^(b - 1)) / (1 + a * d2^b), 0)
      G <- G + clampg(coef * dy) * (alpha * W[, j])
      # repulsion from n_neg random training points per edge
      for (s in seq_len(n_neg)) {
        c_idx <- sample.int(nr, nq, replace = TRUE)
        dy <- Y - Ytr[c_idx, , drop = FALSE]
        d2 <- rowSums(dy * dy)
        coef <- (2 * b) / ((eps + d2) * (1 + a * d2^b))
        G <- G + clampg(coef * dy) * (alpha * W[, j])
      }
    }
    Y <- Y + G
  }
  dimnames(Y) <- list(NULL, paste0(prefix, seq_len(d)))
  Y
}

# ---- recipes step --------------------------------------------------------------

#' UMAP Embedding with Transform of New Data (recipes step)
#'
#' \code{step_ggml_umap()} creates a specification of a recipe step that
#' replaces numeric columns by a UMAP embedding. \code{prep()} fits UMAP on the
#' training rows (kNN graph and layout; distances on the Vulkan GPU when
#' available). \code{bake()} places any rows -- the training rows included --
#' into that embedding uwot-style: nearest training points, a start at the
#' weighted mean of their positions, then a short optimisation in which only
#' the new points move.
#'
#' @param recipe A recipe object.
#' @param ... Selector functions choosing the numeric columns.
#' @param role Role of the new columns.
#' @param trained Logical, set by \code{prep()}.
#' @param num_comp Number of UMAP dimensions (tunable). Two dimensions can use
#'   the GPU layout shader; other numbers use the CPU layout.
#' @param neighbors Size of the neighbourhood graph (tunable).
#' @param min_dist Minimum spacing of points in the embedding (tunable).
#' @param epochs Layout epochs of the fit.
#' @param transform_epochs Optimisation epochs when placing new points.
#' @param backend \code{"auto"} (GPU if available), \code{"vulkan"} or \code{"cpu"}.
#' @param seed Seed of the random negative samples when placing new points.
#' @param prefix Prefix of the new column names (\code{UMAP1}, \code{UMAP2}, ...).
#' @param keep_original_cols Keep the selected columns next to the embedding.
#' @param res The fitted state (set by \code{prep()}).
#' @param columns The selected column names (set by \code{prep()}).
#' @param skip,id Standard recipes step arguments.
#' @return An updated recipe.
#' @details
#' \strong{State size.} Placing new points needs the training data and their
#' embedding, so the prepped step stores both: its size grows with the
#' training set (rows x (columns + num_comp) doubles). It is plain R data and
#' survives \code{saveRDS()}.
#'
#' \strong{Determinism.} The fit uses fixed internal seeds; placing new points
#' draws its negative samples from a local random stream seeded by
#' \code{seed}, without touching the session's random state, so baking the
#' same data twice gives the same result.
#'
#' \strong{Training rows} are placed like new rows; they land close to, but
#' not exactly on, their fitted positions.
#'
#' Missing values are an error: impute first. Scaling the columns first (e.g.
#' \code{recipes::step_normalize()}) is usually advisable, as UMAP uses
#' euclidean distances.
#' @export
#' @examples
#' \donttest{
#' if (requireNamespace("recipes", quietly = TRUE)) {
#'   rec <- recipes::recipe(Species ~ ., data = iris) |>
#'     recipes::step_normalize(recipes::all_numeric_predictors()) |>
#'     step_ggml_umap(recipes::all_numeric_predictors(), backend = "cpu")
#'   head(recipes::bake(recipes::prep(rec), new_data = NULL))
#' }
#' }
step_ggml_umap <- function(recipe, ..., role = "predictor", trained = FALSE,
                           num_comp = 2L, neighbors = 15L, min_dist = 0.1,
                           epochs = 200L, transform_epochs = 30L,
                           backend = "auto", seed = sample.int(10^5, 1),
                           prefix = "UMAP", keep_original_cols = FALSE,
                           res = NULL, columns = NULL, skip = FALSE, id = NULL) {
  if (!requireNamespace("recipes", quietly = TRUE))
    stop("step_ggml_umap() needs the 'recipes' package.", call. = FALSE)
  recipes::add_step(recipe, .step_ggml_umap_new(
    terms = rlang::enquos(...), role = role, trained = trained,
    num_comp = num_comp, neighbors = neighbors, min_dist = min_dist,
    epochs = epochs, transform_epochs = transform_epochs, backend = backend,
    seed = seed, prefix = prefix, keep_original_cols = keep_original_cols,
    res = res, columns = columns, skip = skip,
    id = id %||% recipes::rand_id("ggml_umap")))
}

.step_ggml_umap_new <- function(terms, role, trained, num_comp, neighbors,
                                min_dist, epochs, transform_epochs, backend,
                                seed, prefix, keep_original_cols, res, columns,
                                skip, id) {
  recipes::step(subclass = "ggml_umap", terms = terms, role = role,
                trained = trained, num_comp = num_comp, neighbors = neighbors,
                min_dist = min_dist, epochs = epochs,
                transform_epochs = transform_epochs, backend = backend,
                seed = seed, prefix = prefix,
                keep_original_cols = keep_original_cols, res = res,
                columns = columns, skip = skip, id = id)
}

#' @exportS3Method recipes::prep
prep.step_ggml_umap <- function(x, training, info = NULL, ...) {
  cols <- recipes::recipes_eval_select(x$terms, training, info)
  if (length(cols))
    recipes::check_type(training[, cols], types = c("double", "integer"))
  res <- if (length(cols))
    .ggmlr_umap_fit(training[, cols, drop = FALSE],
                    x[names(.ggmlr_umap_step_defaults)])
  .step_ggml_umap_new(terms = x$terms, role = x$role, trained = TRUE,
                      num_comp = x$num_comp, neighbors = x$neighbors,
                      min_dist = x$min_dist, epochs = x$epochs,
                      transform_epochs = x$transform_epochs,
                      backend = x$backend, seed = x$seed, prefix = x$prefix,
                      keep_original_cols = x$keep_original_cols, res = res,
                      columns = unname(cols), skip = x$skip, id = x$id)
}

#' @exportS3Method recipes::bake
bake.step_ggml_umap <- function(object, new_data, ...) {
  cols <- object$columns
  recipes::check_new_data(cols, object, new_data)
  if (!length(cols)) return(new_data)
  e <- tibble::as_tibble(.ggmlr_umap_transform(
    object$res, new_data[, cols, drop = FALSE], prefix = object$prefix))
  e <- recipes::check_name(e, new_data, object)
  new_data <- tibble::as_tibble(cbind(new_data, e))
  recipes::remove_original_cols(new_data, object, cols)
}

#' @export
print.step_ggml_umap <- function(x, width = max(20, options()$width - 35), ...) {
  recipes::print_step(x$columns, x$terms, x$trained,
                      title = "UMAP embedding (ggml) with ", width = width)
  invisible(x)
}

#' @exportS3Method generics::tidy
tidy.step_ggml_umap <- function(x, ...) {
  terms <- if (recipes::is_trained(x)) x$columns else recipes::sel2char(x$terms)
  tibble::tibble(terms = terms, id = x$id)
}

#' @exportS3Method generics::tunable
tunable.step_ggml_umap <- function(x, ...) {
  tibble::tibble(
    name = c("num_comp", "neighbors", "min_dist"),
    call_info = list(list(pkg = "dials", fun = "num_comp", range = c(1L, 10L)),
                     list(pkg = "dials", fun = "neighbors", range = c(5L, 50L)),
                     list(pkg = "dials", fun = "min_dist", range = c(-4, -0.69))),
    source = "recipe", component = "step_ggml_umap", component_id = x$id)
}

#' @exportS3Method generics::required_pkgs
required_pkgs.step_ggml_umap <- function(x, ...) "ggmlR"

# ---- mlr3pipelines PipeOp ---------------------------------------------------------

# Registered as "ggml_umap" by .register_mlr3pipelines() (R/zzz.R). Training
# returns the fitted embedding of the training rows; predict places new rows.
.make_PipeOpGGMLUMAP <- function() R6::R6Class(
  "PipeOpGGMLUMAP",
  inherit = mlr3pipelines::PipeOpTaskPreproc,
  public = list(
    initialize = function(id = "ggml_umap", param_vals = list()) {
      p <- paradox::ps(
        num_comp         = paradox::p_int(lower = 1L, default = 2L, tags = "train"),
        neighbors        = paradox::p_int(lower = 2L, default = 15L, tags = "train"),
        min_dist         = paradox::p_dbl(lower = 0, default = 0.1, tags = "train"),
        epochs           = paradox::p_int(lower = 1L, default = 200L, tags = "train"),
        transform_epochs = paradox::p_int(lower = 0L, default = 30L, tags = "train"),
        backend          = paradox::p_fct(c("auto", "vulkan", "cpu"), default = "auto",
                                          tags = "train"),
        seed             = paradox::p_int(default = 42L, tags = "train")
      )
      super$initialize(id, param_set = p, param_vals = param_vals,
                       feature_types = c("numeric", "integer"))
    }
  ),
  private = list(
    .train_dt = function(dt, levels, target) {
      st <- .ggmlr_umap_fit(as.matrix(dt), self$param_set$get_values(tags = "train"))
      self$state <- st
      Y <- st$embedding
      dimnames(Y) <- list(NULL, paste0("UMAP", seq_len(ncol(Y))))
      Y
    },
    .predict_dt = function(dt, levels) .ggmlr_umap_transform(self$state, as.matrix(dt))
  )
)
