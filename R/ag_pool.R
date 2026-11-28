# 2-D pooling for the autograd engine, as one tape op ("pool2d").
#
# Layout as ag_conv2d (R/ag_conv.R): an image is one column of C*H*W values in
# ggml order (W fastest, then H, then C), and so is the output [C*OH*OW, B].
#
# Semantics are ggml's, so the device and host paths agree:
#   * a window position outside the image (padding) is skipped, never read;
#   * max: the gradient goes to the FIRST maximum of the window, scanning rows
#     (KH) outer and columns (KW) inner -- ggml_compute_forward_pool_2d_back;
#   * avg: the sum over the positions inside, divided by the full KH*KW.
#
# Device path: ggml_pool_2d / ggml_pool_2d_back (CPU and Vulkan kernels). Host
# path: an index gather in R, the reference, not a fast path.

#' 2-D max and average pooling
#'
#' Pools each channel of a batch of images over \code{kernel_size} windows.
#' Images are columns of \code{x} laid out as for \code{\link{ag_conv2d}}:
#' \code{C*H*W} values with W fastest, then H, then C. The output has the same
#' layout, \code{[C*OH*OW, batch]}, with
#' \code{OH = floor((H + 2*padding - KH) / stride) + 1} (and likewise OW).
#'
#' Padding positions are skipped, as in ggml: \code{ag_max_pool2d} never picks
#' them, and \code{ag_avg_pool2d} divides by the full window \code{KH*KW}
#' (padding counted as zero). The max gradient goes to the first maximum of
#' each window (rows outer, columns inner). On the GPU both directions run as
#' one ggml op, so a tape with pooling stays eligible for the graph backward.
#'
#' @param x ag_tensor \code{[C*H*W, batch]}.
#' @param in_shape \code{c(C, H, W)}.
#' @param kernel_size Window, one or two whole numbers \code{c(KH, KW)}.
#' @param stride One or two whole numbers \code{c(sH, sW)}; defaults to
#'   \code{kernel_size}.
#' @param padding One or two whole numbers \code{c(pH, pW)}, at most half the
#'   window on each axis (default 0).
#' @return ag_tensor \code{[C*OH*OW, batch]}.
#' @seealso \code{\link{ag_conv2d}}
#' @export
#' @examples
#' x <- ag_tensor(matrix(rnorm(2 * 4 * 6 * 3), ncol = 3))   # C=2, H=4, W=6, 3 images
#' y <- ag_max_pool2d(x, in_shape = c(2, 4, 6), kernel_size = 2)
#' dim(y$data)                                              # 2*2*3 = 12 x 3
ag_max_pool2d <- function(x, in_shape, kernel_size, stride = kernel_size, padding = 0L)
  .ag_pool2d(x, "max", in_shape, kernel_size, stride, padding)

#' @rdname ag_max_pool2d
#' @export
ag_avg_pool2d <- function(x, in_shape, kernel_size, stride = kernel_size, padding = 0L)
  .ag_pool2d(x, "avg", in_shape, kernel_size, stride, padding)

.ag_pool2d <- function(x, pool, in_shape, kernel_size, stride, padding) {
  fn <- paste0("ag_", pool, "_pool2d")
  cf <- .ag_pool_conf(in_shape, kernel_size, stride, padding, fn)
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  if (!is_ag_tensor(x)) x <- ag_tensor(as.matrix(x), device = device)
  x_data <- if (device == "gpu") .ag_operand(x) else .ag_data(x)
  if (!.ag_is_handle(x_data) && !is.matrix(x_data)) x_data <- matrix(x_data, ncol = 1L)
  n_img <- cf$IC * cf$IH * cf$IW
  if (.ag_nrow(x_data) != n_img)
    stop(sprintf("%s: x has %d rows, in_shape c(%d, %d, %d) needs %d", fn,
                 .ag_nrow(x_data), cf$IC, cf$IH, cf$IW, n_img), call. = FALSE)
  B <- .ag_ncol(x_data)

  out <- if (device == "gpu") {
    .ag_wrap_result(.ag_gpu_pool2d(x_data, cf, pool, B), device)
  } else {
    ag_tensor(.ag_pool2d_host(x_data, cf, pool)$y, device = device)
  }

  out$requires_grad <- isTRUE(x$requires_grad)
  if (out$requires_grad) {
    x_snap <- x_data
    grad_fn <- function(grad_out)
      list(x = .ag_pool2d_host_grad(.ag_as_matrix(grad_out), .ag_as_matrix(x_snap),
                                    cf, pool))
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "pool2d", x_snap = x_snap,
              conf = cf, pool = pool, batch = B)
  }
  out
}

# The geometry of one pooling, checked; H/W pairs in torch order (H first).
.ag_pool_conf <- function(in_shape, kernel_size, stride, padding, fn) {
  whole <- function(v, nm, min) {
    if (!is.numeric(v) || !(length(v) %in% 1:2) || anyNA(v) || any(v != round(v)) ||
        any(v < min))
      stop(sprintf("%s: %s must be one or two whole numbers >= %d", fn, nm, min),
           call. = FALSE)
    as.integer(rep_len(v, 2L))
  }
  if (!is.numeric(in_shape) || length(in_shape) != 3L || anyNA(in_shape) ||
      any(in_shape < 1) || any(in_shape != round(in_shape)))
    stop(fn, ": in_shape must be c(C, H, W), positive whole numbers", call. = FALSE)
  in_shape <- as.integer(in_shape)
  k <- whole(kernel_size, "kernel_size", 1L)
  s <- whole(stride, "stride", 1L)
  p <- whole(padding, "padding", 0L)
  # Every window then holds at least one pixel of the image, so a max is
  # always a value of x (never the -FLT_MAX ggml starts from).
  if (any(2L * p > k))
    stop(fn, ": padding must be at most half of kernel_size on each axis", call. = FALSE)
  OH <- (in_shape[2L] + 2L * p[1L] - k[1L]) %/% s[1L] + 1L
  OW <- (in_shape[3L] + 2L * p[2L] - k[2L]) %/% s[2L] + 1L
  if (OH < 1L || OW < 1L)
    stop(sprintf("%s: a %dx%d window does not fit a %dx%d image with padding %dx%d",
                 fn, k[1L], k[2L], in_shape[2L], in_shape[3L], p[1L], p[2L]), call. = FALSE)
  list(IC = in_shape[1L], IH = in_shape[2L], IW = in_shape[3L],
       KH = k[1L], KW = k[2L], sH = s[1L], sW = s[2L], pH = p[1L], pW = p[2L],
       OH = OH, OW = OW)
}

# ---- host (reference) path --------------------------------------------------

# Row of the image column each window position reads: [KH*KW, C*OH*OW], window
# positions in ggml's scan order (kw fastest, then kh), outputs in layout order
# (ow fastest, then oh, then c). A position outside the image reads row
# C*H*W + 1, the pad row the callers append.
.ag_pool_idx_cache <- new.env(parent = emptyenv())
.ag_pool_index <- function(cf) {
  key <- paste(unlist(cf), collapse = ",")
  idx <- .ag_pool_idx_cache[[key]]
  if (!is.null(idx)) return(idx)
  g <- expand.grid(kw = 0:(cf$KW - 1L), kh = 0:(cf$KH - 1L),
                   ow = 0:(cf$OW - 1L), oh = 0:(cf$OH - 1L), c = 0:(cf$IC - 1L))
  ix <- g$ow * cf$sW - cf$pW + g$kw
  iy <- g$oh * cf$sH - cf$pH + g$kh
  inside <- ix >= 0L & ix < cf$IW & iy >= 0L & iy < cf$IH
  n_img <- cf$IC * cf$IH * cf$IW
  idx <- matrix(ifelse(inside, 1L + ix + cf$IW * (iy + cf$IH * g$c), n_img + 1L),
                cf$KH * cf$KW)
  .ag_pool_idx_cache[[key]] <- idx
  idx
}

# Forward: y [C*OH*OW, B]; for max also the row each output took (its argmax).
.ag_pool2d_host <- function(x, cf, pool) {
  idx <- .ag_pool_index(cf)
  B <- ncol(x); Q <- ncol(idx)
  if (pool == "max") {
    xp <- rbind(x, -Inf)
    y <- matrix(-Inf, Q, B)
    arg <- matrix(nrow(xp), Q, B)
    for (k in seq_len(nrow(idx))) {
      v <- xp[idx[k, ], , drop = FALSE]
      upd <- v > y                         # strict: the first maximum stays
      y[upd] <- v[upd]
      arg[upd] <- rep(idx[k, ], B)[upd]
    }
    list(y = y, arg = arg)
  } else {
    xp <- rbind(x, 0)
    y <- matrix(0, Q, B)
    for (k in seq_len(nrow(idx))) y <- y + xp[idx[k, ], , drop = FALSE]
    list(y = y / nrow(idx))
  }
}

# Backward: dx [C*H*W, B] from g [C*OH*OW, B].
.ag_pool2d_host_grad <- function(g, x, cf, pool) {
  n_img <- cf$IC * cf$IH * cf$IW
  B <- ncol(x)
  off <- rep((seq_len(B) - 1L) * (n_img + 1L), each = nrow(g))
  if (pool == "max") {
    rows <- as.vector(.ag_pool2d_host(x, cf, "max")$arg) + off
    vals <- as.vector(g)
  } else {
    idx <- .ag_pool_index(cf)
    rows <- as.vector(vapply(seq_len(nrow(idx)), function(k)
      rep(idx[k, ], B) + off, numeric(length(g))))
    vals <- rep(as.vector(g) / nrow(idx), nrow(idx))
  }
  s <- rowsum(vals, rows)
  dxp <- numeric((n_img + 1L) * B)
  dxp[as.integer(rownames(s))] <- s[, 1L]
  matrix(dxp, n_img + 1L, B)[seq_len(n_img), , drop = FALSE]
}

# ---- device path ------------------------------------------------------------

.ag_pool_ggml_op <- function(pool) if (pool == "max") GGML_OP_POOL_MAX else GGML_OP_POOL_AVG

.ag_gpu_pool2d <- function(x_data, cf, pool, B) {
  op <- .ag_pool_ggml_op(pool)
  .ag_run_op(
    op_fn = function(ctx, ptrs) {
      x4 <- ggml_reshape_4d(ctx, .ag_f32(ctx, ptrs[[1L]]), cf$IW, cf$IH, cf$IC, B)
      y4 <- ggml_pool_2d(ctx, x4, op, k0 = cf$KW, k1 = cf$KH, s0 = cf$sW, s1 = cf$sH,
                         p0 = cf$pW, p1 = cf$pH)
      ggml_reshape_2d(ctx, y4, cf$OW * cf$OH * cf$IC, B)
    },
    inputs    = list(x_data),
    out_shape = c(cf$IC * cf$OH * cf$OW, B),
    resident  = .ag_is_handle(x_data)
  )
}
