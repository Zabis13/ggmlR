# Scatter-add for the autograd engine, as one tape op ("scatter_add").
#
# out[, j] = sum of the columns x[, k] whose index[k] == j. The adjoint of a
# column gather, so the backward is that gather: dx = g[, index + 1].
#
# Device path: ggml_get_rows_back -- the ggmlR Vulkan shader with float atomics
# that ag_embedding's backward uses -- so repeated indices add up, in an order
# that may vary between runs (the last bits). Backward: ggml_get_rows.

#' Scatter-add columns by index
#'
#' Adds the columns of \code{x} into the columns of a zero \code{[D, size]}
#' result given by \code{index}: \code{out[, j + 1]} is the sum of the columns
#' \code{x[, k]} with \code{index[k] == j}. Repeated indices add up; columns no
#' index points at stay zero. The gradient with respect to \code{x} is the
#' column gather \code{g[, index + 1]}.
#'
#' A typical use is the C51 (distributional RL) projection: each target atom's
#' probability mass is split between the two neighbouring support points, and
#' both parts are scatter-added into the projected distribution
#' (one \code{ag_scatter_add} per neighbour, over the flattened
#' \code{batch * atoms} positions).
#'
#' On the GPU the scatter runs on the device (\code{ggml_get_rows_back}, float
#' atomics: the order of the sums, hence the last bits, may vary between
#' runs), and an \code{index} computed on the device is used there without a
#' round trip. A device without float atomics computes the forward on the host.
#'
#' @param x ag_tensor or numeric matrix \code{[D, M]}.
#' @param index \code{M} whole numbers, \strong{0-based}, in \code{0..size-1}:
#'   a numeric vector, or an ag_tensor of \code{M} elements (values in f32,
#'   exact below \eqn{2^{24}}; on the device they are clamped into range, as
#'   they cannot be checked there).
#' @param size Number of result columns.
#' @return ag_tensor \code{[D, size]}.
#' @seealso \code{\link{ag_gather}}, \code{\link{ag_embedding}}
#' @export
#' @examples
#' x <- ag_tensor(matrix(1:6, 1, 6))
#' ag_scatter_add(x, c(0, 2, 2, 1, 0, 2), size = 4)$data   # 6 4 12 0
ag_scatter_add <- function(x, index, size) {
  if (!is.numeric(size) || length(size) != 1L || is.na(size) || size < 1 ||
      size != round(size))
    stop("ag_scatter_add: size must be a positive whole number", call. = FALSE)
  size <- as.integer(size)
  if (size >= 2^24)
    stop("ag_scatter_add: size from 2^24 on is not exact in f32 indices", call. = FALSE)
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  if (!is_ag_tensor(x)) x <- ag_tensor(as.matrix(x), device = device)
  x_data <- if (device == "gpu") .ag_operand(x) else .ag_data(x)
  if (!.ag_is_handle(x_data) && !is.matrix(x_data)) x_data <- matrix(x_data, nrow = 1L)
  D <- .ag_nrow(x_data); M <- .ag_ncol(x_data)

  # index: host vector (checked) or a device tensor (kept there, clamped)
  dev_idx <- is_ag_tensor(index) && identical(index$device, "gpu") && device == "gpu"
  if (dev_idx) {
    idx <- .ag_operand(index)
    if (prod(.ag_dim(idx)) != M)
      stop(sprintf("ag_scatter_add: index has %d elements, x has %d columns",
                   prod(.ag_dim(idx)), M), call. = FALSE)
  } else {
    idx <- as.numeric(if (is_ag_tensor(index)) .ag_as_matrix(.ag_data(index)) else index)
    if (length(idx) != M)
      stop(sprintf("ag_scatter_add: index has %d elements, x has %d columns",
                   length(idx), M), call. = FALSE)
    if (anyNA(idx) || any(idx != round(idx)) || any(idx < 0) || any(idx > size - 1))
      stop(sprintf("ag_scatter_add: index must be whole numbers in 0..%d", size - 1L),
           call. = FALSE)
  }

  if (device == "gpu" && .ag_bwd_get_rows_back_ok()) {
    idx_op <- if (dev_idx) idx else matrix(idx, ncol = 1L)
    res <- .ag_run_op(
      op_fn = function(ctx, ptrs) {
        xx  <- .ag_f32(ctx, ptrs[[1L]])
        if (!ggml_is_contiguous(xx)) xx <- ggml_cont(ctx, xx)
        ids <- .ag_scatter_ids(ctx, ptrs[[2L]], M, size)
        shp <- ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, size)
        ggml_get_rows_back(ctx, xx, ids, shp)
      },
      inputs    = list(x_data, idx_op),
      out_shape = c(D, size),
      dtype     = "f32",
      resident  = .ag_is_handle(x_data) || dev_idx
    )
    out <- .ag_wrap_result(res, "gpu", dtype = "f32")
  } else {
    hi <- if (dev_idx) as.numeric(.ag_as_matrix(idx)) else idx
    out <- ag_tensor(.ag_scatter_host(.ag_as_matrix(x_data), hi, size), device = device)
  }

  out$requires_grad <- isTRUE(x$requires_grad)
  if (out$requires_grad) {
    grad_fn <- function(grad_out) {
      hi <- if (dev_idx) as.numeric(.ag_as_matrix(idx)) else idx
      list(x = .ag_as_matrix(grad_out)[, hi + 1, drop = FALSE])
    }
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "scatter_add", idx = idx,
              size = size, n_idx = M)
  }
  out
}

# Indices (f32, as uploaded or computed) -> I32 vector of n, clamped into
# 0..size-1 so a device index out of range cannot write outside the result.
.ag_scatter_ids <- function(ctx, i, n, size) {
  safe <- ggml_clamp(ctx, .ag_f32(ctx, i), 0, size - 1)
  ggml_reshape_1d(ctx, ggml_cast(ctx, safe, GGML_TYPE_I32), n)
}

.ag_scatter_host <- function(x, idx, size) {
  out <- matrix(0, nrow(x), size)
  s <- rowsum(t(x), idx)                      # one row per distinct index
  out[, as.integer(rownames(s)) + 1L] <- t(s)
  out
}
