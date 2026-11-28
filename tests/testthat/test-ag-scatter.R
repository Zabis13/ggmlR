# ag_scatter_add: forward against rowsum, gradient (the column gather)
# against finite differences, a C51 projection against plain R, and on the GPU
# the device forward and the graph backward against the host path.

skip_if_no_gpu_sc <- function() {
  if (!ggml_vulkan_available() || ggml_vulkan_device_count() < 1L)
    skip("no Vulkan device")
}

sc_ref <- function(x, idx, size) {
  out <- matrix(0, nrow(x), size)
  for (k in seq_along(idx)) out[, idx[k] + 1] <- out[, idx[k] + 1] + x[, k]
  out
}

test_that("scatter_add forward: repeats add up, untouched columns stay zero", {
  ag_device("cpu")
  set.seed(41L)
  x <- matrix(rnorm(3 * 7), 3, 7)
  idx <- c(4, 0, 4, 2, 0, 4, 5)            # 1, 3 never hit; both ends of 0..5
  y <- ag_scatter_add(ag_tensor(x), idx, size = 6)
  expect_equal(as.matrix(y$data), sc_ref(x, idx, 6), tolerance = 1e-12)
  expect_equal(as.matrix(y$data)[, c(2, 4)], matrix(0, 3, 2))
})

test_that("scatter_add gradient is the column gather (finite differences)", {
  ag_device("cpu")
  set.seed(42L)
  X <- ag_param(matrix(rnorm(2 * 6), 2, 6))
  idx <- c(1, 3, 1, 0, 3, 3)
  C <- matrix(rnorm(2 * 4), 2, 4)
  expect_true(ag_gradcheck(
    function(ins) ag_sum(ag_mul(ag_scatter_add(ins$X, idx, 4), ag_tensor(C))),
    inputs = list(X = X), atol = 1e-6, quiet = TRUE))
  # a fresh parameter: ag_gradcheck's backward left X$grad set, and backward()
  # adds to an existing gradient
  X <- ag_param(as.matrix(X$data))
  with_grad_tape({ loss <- ag_sum(ag_mul(ag_scatter_add(X, idx, 4), ag_tensor(C))) })
  backward(loss)
  expect_equal(ag_grad(X), C[, idx + 1], ignore_attr = TRUE)
})

test_that("scatter_add arguments are checked", {
  x <- ag_tensor(matrix(1, 1, 3))
  expect_error(ag_scatter_add(x, c(0, 1), 3), "3 columns")
  expect_error(ag_scatter_add(x, c(0, 1, 3), 3), "0\\.\\.2")
  expect_error(ag_scatter_add(x, c(0, 0.5, 1), 3), "0\\.\\.2")
  expect_error(ag_scatter_add(x, c(0, 1, 2), 0), "size")
})

# C51 projection of a target distribution onto the support, written as two
# scatter-adds over the flattened batch * atoms positions.
c51_project <- function(p, tz, vmin, vmax, n_atoms, scatter) {
  B <- ncol(p)
  dz <- (vmax - vmin) / (n_atoms - 1)
  b  <- (pmin(pmax(tz, vmin), vmax) - vmin) / dz            # [atoms, B]
  l  <- floor(b); u <- ceiling(b)
  wl <- (u - b) + (l == u)                                  # l == u: all mass to l
  wu <- b - l
  off <- rep((seq_len(B) - 1) * n_atoms, each = n_atoms)
  scatter(as.vector(p * wl), as.vector(l) + off, as.vector(p * wu), as.vector(u) + off,
          B * n_atoms)
}

test_that("a C51 projection with ag_scatter_add matches plain R", {
  ag_device("cpu")
  set.seed(43L)
  n_atoms <- 11L; B <- 4L
  p  <- apply(matrix(runif(n_atoms * B), n_atoms, B), 2, function(v) v / sum(v))
  z  <- seq(-2, 2, length.out = n_atoms)
  tz <- 0.5 + 0.9 * matrix(z, n_atoms, B) + rep(c(0, 0.3, -2.5, 1), each = n_atoms)
  ref <- c51_project(p, tz, -2, 2, n_atoms, function(vl, il, vu, iu, n) {
    m <- numeric(n)
    for (k in seq_along(il)) m[il[k] + 1] <- m[il[k] + 1] + vl[k]
    for (k in seq_along(iu)) m[iu[k] + 1] <- m[iu[k] + 1] + vu[k]
    m
  })
  got <- c51_project(p, tz, -2, 2, n_atoms, function(vl, il, vu, iu, n) {
    as.numeric(ag_add(ag_scatter_add(ag_tensor(matrix(vl, 1)), il, n),
                      ag_scatter_add(ag_tensor(matrix(vu, 1)), iu, n))$data)
  })
  expect_equal(got, ref, tolerance = 1e-12)
  # probability mass is preserved per sample
  expect_equal(colSums(matrix(got, n_atoms, B)), rep(1, B), tolerance = 1e-12)
})

test_that("on the GPU: device forward, device index, graph backward", {
  skip_if_no_gpu_sc()
  on.exit(ag_device("cpu"), add = TRUE)
  bwd <- ggmlR:::ag_backward_graph
  set.seed(44L)
  x0 <- matrix(rnorm(3 * 9), 3, 9)
  idx <- c(2, 0, 2, 5, 5, 5, 1, 0, 6)
  C <- matrix(rnorm(3 * 7), 3, 7)
  ag_device("gpu")
  for (dev_index in c(FALSE, TRUE)) {
    info <- if (dev_index) "device index" else "host index"
    ix <- if (dev_index) ag_tensor(matrix(idx, 1)) else idx
    y <- ag_scatter_add(ag_tensor(x0), ix, 7)
    expect_equal(as.matrix(ggmlR:::.ag_data(y)), sc_ref(x0, idx, 7),
                 tolerance = 1e-5, ignore_attr = TRUE, info = info)
    grads <- list()
    for (on in c(FALSE, TRUE)) {
      old <- bwd(on)
      X <- ag_param(x0)
      with_grad_tape({ loss <- ag_sum(ag_mul(ag_scatter_add(X, ix, 7), ag_tensor(C))) })
      backward(loss)
      if (on) expect_identical(ggmlR:::ag_backward_path(), "graph", info = info)
      grads[[as.character(on)]] <- ag_grad(X)
      bwd(old)
    }
    expect_equal(grads[["TRUE"]], C[, idx + 1], tolerance = 1e-5,
                 ignore_attr = TRUE, info = info)
    expect_equal(grads[["FALSE"]], C[, idx + 1], tolerance = 1e-5,
                 ignore_attr = TRUE, info = info)
  }
})
