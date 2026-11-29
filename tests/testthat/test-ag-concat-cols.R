# ag_concat_cols() (cbind of any number of tensors, one tape node, a balanced
# ggml_concat tree along ne1 on the GPU) and ag_slice_cols(). Widths are
# deliberately unequal, so a wrong column offset cannot hide behind equal sizes;
# 1..7 inputs cover odd counts of the tree.

has_gpu_cc <- function() ggml_vulkan_available() && ggml_vulkan_device_count() >= 1L
skip_if_no_gpu_cc <- function() skip_if_not(has_gpu_cc(), "no Vulkan device")

set.seed(11L)
WIDTHS <- c(1L, 3L, 2L, 5L, 1L, 4L, 2L)
MATS <- lapply(WIDTHS, function(w) matrix(rnorm(3 * w), 3, w))
A0 <- MATS[[2]]; B0 <- MATS[[1]]; C0 <- MATS[[4]]            # 3, 1, 5 columns
W0 <- matrix(rnorm(2 * 3), 2, 3)
T0 <- matrix(rnorm(2 * 9), 2, 9)

cc_loss <- function(A, B, C, W) ag_mse_loss(ag_matmul(W, ag_concat_cols(A, B, C)), T0)

test_that("forward equals cbind for 1..7 inputs (odd counts), args and list, CPU and GPU", {
  on.exit(ag_device("cpu"), add = TRUE)
  for (dev in c("cpu", if (has_gpu_cc()) "gpu")) {
    ag_device(dev)
    for (k in seq_along(MATS)) {
      xs <- lapply(MATS[seq_len(k)], ag_tensor)
      ref <- do.call(cbind, MATS[seq_len(k)])
      info <- paste(dev, "k =", k)
      expect_equal(as.matrix(ag_concat_cols(xs)), ref, tolerance = 1e-6, info = info)
      expect_equal(as.matrix(do.call(ag_concat_cols, xs)), ref, tolerance = 1e-6, info = info)
    }
  }
})

test_that("ag_slice_cols takes the columns, CPU and GPU", {
  on.exit(ag_device("cpu"), add = TRUE)
  X0 <- do.call(cbind, MATS)                                   # 3 x 18
  for (dev in c("cpu", if (has_gpu_cc()) "gpu")) {
    ag_device(dev)
    x <- ag_tensor(X0)
    for (fr in c(0L, 4L, 17L)) {
      n <- if (fr == 17L) 1L else 5L
      expect_equal(as.matrix(ag_slice_cols(x, fr, n)), X0[, fr + seq_len(n), drop = FALSE],
                   tolerance = 1e-6, info = paste(dev, fr))
    }
  }
})

test_that("errors: empty, list plus arguments, rows and dtype mismatch, slice bounds", {
  ag_device("cpu")
  a <- ag_tensor(A0); b <- ag_tensor(B0)
  expect_error(ag_concat_cols(), "no tensors given")
  expect_error(ag_concat_cols(list()), "no tensors given")
  expect_error(ag_concat_cols(list(a, b), b), "as arguments or as one list, not both")
  expect_error(ag_concat_cols(a, b, ag_tensor(matrix(0, 4, 2))),
               "input 3 has 4 rows, input 1 has 3")
  expect_error(ag_concat_cols(ag_tensor(A0, dtype = "f32"), ag_tensor(B0, dtype = "f16")),
               "input 1 is f32, input 2 is f16; the dtypes must match")
  expect_error(ag_slice_cols(a, 2L, 2L), "columns 2..3 are outside x \\(3 columns\\)")
  expect_error(ag_slice_cols(a, -1L, 1L), "non-negative")
  expect_error(ag_slice_cols(a, 0L, 0L), "positive")
})

test_that("a single input is returned as it is, with no tape node", {
  ag_device("cpu")
  a <- ag_param(A0)
  with_grad_tape({
    n0 <- .ag_tape$nodes$len()
    r1 <- ag_concat_cols(a); r2 <- ag_concat_cols(list(a))
    n1 <- .ag_tape$nodes$len()
  })
  expect_identical(r1, a); expect_identical(r2, a)
  expect_equal(n1, n0)
})

test_that("T inputs are one tape node", {
  ag_device("cpu")
  xs <- lapply(MATS, ag_param)
  with_grad_tape({
    n0 <- .ag_tape$nodes$len()
    out <- ag_concat_cols(xs)
    n1 <- .ag_tape$nodes$len()
  })
  expect_equal(n1 - n0, 1L)
  expect_identical(.ag_tape$nodes$get()[[n1]]$op, "concat_cols")
})

test_that("gradients match finite differences (unequal widths, concat and slice)", {
  ag_device("cpu")
  A <- ag_param(A0); B <- ag_param(B0); C <- ag_param(C0); W <- ag_tensor(W0)
  expect_true(ag_gradcheck(fn = function(ins) cc_loss(ins$A, ins$B, ins$C, W),
                           inputs = list(A = A, B = B, C = C), atol = 1e-4, quiet = TRUE))
  X <- ag_param(do.call(cbind, MATS))
  M <- ag_tensor(matrix(seq_len(3 * 5) / 10, 3, 5))
  expect_true(ag_gradcheck(fn = function(ins) ag_sum(ag_mul(ag_slice_cols(ins$X, 4L, 5L), M)),
                           inputs = list(X = X), atol = 1e-4, quiet = TRUE))
})

test_that("an input without gradient gets none, the others their own columns", {
  ag_device("cpu")
  A <- ag_param(A0); B <- ag_tensor(B0); C <- ag_param(C0)
  with_grad_tape(loss <- cc_loss(A, B, C, ag_tensor(W0)))
  backward(loss)
  expect_null(B$grad)
  ref <- (2 / length(T0)) * crossprod(W0, W0 %*% cbind(A0, B0, C0) - T0)   # 3 x 9
  expect_equal(ag_grad(A), ref[, 1:3], tolerance = 1e-6)
  expect_equal(ag_grad(C), ref[, 5:9], tolerance = 1e-6)
})

test_that("on the GPU forward and graph backward equal the CPU (7 inputs, mixed grads)", {
  skip_if_no_gpu_cc()
  on.exit(ag_device("cpu"), add = TRUE)
  Tg <- matrix(rnorm(2 * sum(WIDTHS)), 2, sum(WIDTHS))
  run <- function(dev) {
    ag_device(dev)
    # 18 columns: without GGML_PREC_F32 a Vulkan f32 matmul with n > 8 runs at
    # f16 precision (~1e-4 off the CPU), which would hide nothing about the
    # join but fail the comparison.
    ag_local_mode(matmul_precision = "f32")
    old <- ggmlR:::ag_backward_graph(TRUE)
    on.exit(ggmlR:::ag_backward_graph(old), add = TRUE)
    xs <- lapply(seq_along(MATS), function(k)
      if (k %in% c(3L, 6L)) ag_tensor(MATS[[k]]) else ag_param(MATS[[k]]))
    W <- ag_param(W0)
    with_grad_tape({
      h <- ag_concat_cols(xs)                                  # 3 x 18
      h <- ag_concat_cols(ag_slice_cols(h, 10L, 8L), ag_slice_cols(h, 0L, 10L))
      loss <- ag_mse_loss(ag_matmul(W, h), Tg)
    })
    backward(loss)
    list(path = ggmlR:::ag_backward_path(), loss = as.numeric(as.matrix(loss)),
         g = lapply(xs, function(x) if (isTRUE(x$requires_grad)) ag_grad(x)),
         gW = ag_grad(W), const = list(xs[[3]]$grad, xs[[6]]$grad))
  }
  cpu <- run("cpu"); gpu <- run("gpu")
  expect_identical(gpu$path, "graph")
  expect_equal(gpu$loss, cpu$loss, tolerance = 1e-5)
  for (k in seq_along(MATS))
    expect_equal(gpu$g[[k]], cpu$g[[k]], tolerance = 1e-5, info = paste("input", k))
  expect_equal(gpu$gW, cpu$gW, tolerance = 1e-5)
  expect_null(gpu$const[[1]]); expect_null(gpu$const[[2]])
})

test_that("ag_concat_cols and ag_slice_cols work inside ag_capture", {
  on.exit(ag_device("cpu"), add = TRUE)
  for (dev in c("cpu", if (has_gpu_cc()) "gpu")) {
    ag_device(dev)
    W <- ag_param(W0)
    f <- ag_capture(function(a, b, c)
      ag_matmul(W, ag_slice_cols(ag_concat_cols(a, b, c), 1L, 7L)), params = list(W))
    expect_equal(f(a = A0, b = B0, c = C0), W0 %*% cbind(A0, B0, C0)[, 2:8],
                 tolerance = 1e-5, info = dev)
    A1 <- A0 + 1
    expect_equal(f(a = A1, b = B0, c = C0), W0 %*% cbind(A1, B0, C0)[, 2:8],
                 tolerance = 1e-5, info = dev)
  }
})
