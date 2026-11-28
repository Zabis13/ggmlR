# ag_max_pool2d / ag_avg_pool2d: forward against a plain-loop reference,
# gradients against finite differences, ggml's tie and padding rules, and on
# the GPU the forward and the graph backward against the host path.
#
# Shapes are asymmetric (H != W, KH != KW, sH != sW, C > 1) so a swapped axis
# cannot pass.

skip_if_no_gpu_pool <- function() {
  if (!ggml_vulkan_available() || ggml_vulkan_device_count() < 1L)
    skip("no Vulkan device")
}

# Reference written independently of R/ag_pool.R: loops over an array
# [W, H, C, B] (ggml order), padding skipped, avg over the full window.
pool_ref <- function(x, C, H, W, k, s, p, pool) {
  B <- ncol(x)
  a <- array(x, c(W, H, C, B))
  OH <- (H + 2 * p[1] - k[1]) %/% s[1] + 1
  OW <- (W + 2 * p[2] - k[2]) %/% s[2] + 1
  out <- array(0, c(OW, OH, C, B))
  for (b in 1:B) for (c in 1:C) for (oy in 1:OH) for (ox in 1:OW) {
    vals <- c()
    for (ky in 1:k[1]) for (kx in 1:k[2]) {
      iy <- (oy - 1) * s[1] - p[1] + ky
      ix <- (ox - 1) * s[2] - p[2] + kx
      if (iy >= 1 && iy <= H && ix >= 1 && ix <= W) vals <- c(vals, a[ix, iy, c, b])
    }
    out[ox, oy, c, b] <- if (pool == "max") max(vals) else sum(vals) / (k[1] * k[2])
  }
  matrix(out, ncol = B)
}

pool_cases <- list(
  list(k = c(2L, 3L), s = c(2L, 1L), p = c(0L, 0L)),
  list(k = c(3L, 2L), s = c(1L, 2L), p = c(1L, 1L)),
  list(k = c(3L, 3L), s = c(2L, 2L), p = c(1L, 0L)))

pool_fn <- function(pool) if (pool == "max") ag_max_pool2d else ag_avg_pool2d

test_that("pooling forward matches a plain-loop reference on the CPU", {
  ag_device("cpu")
  set.seed(31L)
  C <- 2L; H <- 7L; W <- 6L; B <- 3L
  x <- matrix(rnorm(C * H * W * B), ncol = B)
  for (pool in c("max", "avg")) for (cs in pool_cases) {
    y <- pool_fn(pool)(ag_tensor(x), c(C, H, W), cs$k, cs$s, cs$p)
    expect_equal(as.matrix(y$data), pool_ref(x, C, H, W, cs$k, cs$s, cs$p, pool),
                 tolerance = 1e-12, info = paste(pool, paste(unlist(cs), collapse = ",")))
  }
})

test_that("pooling gradients match finite differences on the CPU", {
  ag_device("cpu")
  set.seed(32L)
  C <- 2L; H <- 5L; W <- 6L; B <- 2L
  # distinct values: a max with a tie has no derivative to compare against
  x0 <- matrix(sample(C * H * W * B) / 10, ncol = B)
  for (pool in c("max", "avg")) for (cs in pool_cases[1:2]) {
    X <- ag_param(x0)
    ok <- ag_gradcheck(
      function(ins) ag_sum(ag_mul(pool_fn(pool)(ins$X, c(C, H, W), cs$k, cs$s, cs$p),
                                  pool_fn(pool)(ins$X, c(C, H, W), cs$k, cs$s, cs$p))),
      inputs = list(X = X), atol = 1e-4, quiet = TRUE)
    expect_true(ok, info = paste(pool, paste(unlist(cs), collapse = ",")))
  }
})

test_that("a max with ties sends the gradient to the first maximum (rows outer)", {
  ag_device("cpu")
  # One channel, 2x2 image, one 2x2 window, all four equal: ggml picks the
  # first in its scan (ky outer, kx inner) -- position (x=0, y=0), row 1.
  X <- ag_param(matrix(1, 4, 1))
  with_grad_tape({ loss <- ag_sum(ag_max_pool2d(X, c(1L, 2L, 2L), 2L)) })
  backward(loss)
  expect_equal(as.numeric(ag_grad(X)), c(1, 0, 0, 0))
  # Equal maxima at (x=1, y=0) and (x=0, y=1): the scan reaches y=0 first.
  X <- ag_param(matrix(c(0, 5, 5, 1), 4, 1))
  with_grad_tape({ loss <- ag_sum(ag_max_pool2d(X, c(1L, 2L, 2L), 2L)) })
  backward(loss)
  expect_equal(as.numeric(ag_grad(X)), c(0, 1, 0, 0))
})

test_that("pooling arguments are checked", {
  x <- ag_tensor(matrix(0, 2 * 4 * 4, 1))
  expect_error(ag_max_pool2d(x, c(2, 4, 4), 2, padding = 2), "half")
  expect_error(ag_max_pool2d(x, c(2, 4, 5), 2), "rows")
  expect_error(ag_avg_pool2d(x, c(2, 4, 4), 5), "does not fit")
})

test_that("on the GPU: forward matches the host, graph backward matches closures", {
  skip_if_no_gpu_pool()
  on.exit(ag_device("cpu"), add = TRUE)
  bwd <- ggmlR:::ag_backward_graph
  path <- ggmlR:::ag_backward_path
  set.seed(33L)
  C <- 2L; H <- 7L; W <- 6L; B <- 3L
  x0 <- matrix(sample(C * H * W * B) / 10, ncol = B)   # distinct: no ties
  for (pool in c("max", "avg")) for (cs in pool_cases) {
    info <- paste(pool, paste(unlist(cs), collapse = ","))
    ag_device("gpu")
    y <- pool_fn(pool)(ag_tensor(x0), c(C, H, W), cs$k, cs$s, cs$p)
    expect_equal(as.matrix(ggmlR:::.ag_data(y)),
                 pool_ref(x0, C, H, W, cs$k, cs$s, cs$p, pool),
                 tolerance = 1e-6, ignore_attr = TRUE, info = info)

    grads <- list()
    for (on in c(FALSE, TRUE)) {
      old <- bwd(on)
      X <- ag_param(x0)
      Wt <- ag_tensor(matrix(seq_len(C * ((H + 2 * cs$p[1] - cs$k[1]) %/% cs$s[1] + 1) *
                                       ((W + 2 * cs$p[2] - cs$k[2]) %/% cs$s[2] + 1) * B) / 7,
                             ncol = B))
      with_grad_tape({
        loss <- ag_sum(ag_mul(pool_fn(pool)(X, c(C, H, W), cs$k, cs$s, cs$p), Wt))
      })
      backward(loss)
      if (on) expect_identical(path(), "graph", info = info)
      grads[[as.character(on)]] <- ag_grad(X)
      bwd(old)
    }
    expect_equal(grads[["TRUE"]], grads[["FALSE"]], tolerance = 1e-5, info = info)
  }
})

test_that("on the GPU a max with ties follows the same first-maximum rule", {
  skip_if_no_gpu_pool()
  ag_device("gpu")
  on.exit(ag_device("cpu"), add = TRUE)
  bwd <- ggmlR:::ag_backward_graph
  old <- bwd(TRUE); on.exit(bwd(old), add = TRUE)
  X <- ag_param(matrix(c(0, 5, 5, 1), 4, 1))
  with_grad_tape({ loss <- ag_sum(ag_max_pool2d(X, c(1L, 2L, 2L), 2L)) })
  backward(loss)
  expect_identical(ggmlR:::ag_backward_path(), "graph")
  expect_equal(as.numeric(ag_grad(X)), c(0, 1, 0, 0))
})
