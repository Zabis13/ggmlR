# Functional batch_norm is real batch normalization (it used to be an alias of
# rms_norm): batch statistics in training, running estimates at inference,
# calibrated after fit by nn_bn_calibrate_functional(). The reference values
# are computed here in plain R.

fbn_backends <- function() {
  ok <- tryCatch(isTRUE(ggml_vulkan_available()) && ggml_vulkan_device_count() > 0,
                 error = function(e) FALSE)
  c("cpu", if (ok) "vulkan")
}

fbn_get <- function(m, node, what)
  ggml_backend_tensor_get_data(m[["node_weights"]][[node$id]][[what]])

fbn_data <- function(n = 96L, d = 4L) {
  set.seed(21L)
  # distinct per-column location and scale, so a missing centring or scaling
  # shows up in the statistics
  x <- sweep(sweep(matrix(rnorm(n * d), n, d), 2, c(1, 3, 0.5, 2), "*"),
             2, c(5, -2, 0, 10), "+")
  list(x = x, y = matrix(rnorm(n * d), n, d))
}

pop_var <- function(x) colMeans(x^2) - colMeans(x)^2

for (backend in fbn_backends()) {
  test_that(paste0("[", backend, "] functional batch_norm: running stats and inference formula"), {
    d   <- fbn_data()
    inp <- ggml_input(shape = 4L)
    bn  <- inp |> ggml_layer_batch_norm()
    m   <- ggml_compile(ggml_model(inp, bn), loss = "mse", backend = backend)
    m   <- ggml_fit(m, d$x, d$y, epochs = 3L, batch_size = 32L, verbose = 0L)

    rm <- fbn_get(m, bn, "running_mean"); rv <- fbn_get(m, bn, "running_var")
    expect_equal(rm, colMeans(d$x), tolerance = 1e-4)
    expect_equal(rv, pop_var(d$x), tolerance = 1e-3)

    g <- fbn_get(m, bn, "gamma"); b <- fbn_get(m, bn, "beta")
    ref <- sweep(sweep(sweep(d$x, 2, rm, "-"), 2, sqrt(rv + 1e-5), "/"), 2, g, "*")
    ref <- sweep(ref, 2, b, "+")
    p <- ggml_predict(m, d$x, batch_size = 32L)
    expect_equal(unname(p), unname(ref), tolerance = 1e-3)

    # inference does not depend on which samples share the batch
    p5 <- ggml_predict(m, d$x[1:5, , drop = FALSE], batch_size = 5L)
    expect_equal(p5, p[1:5, , drop = FALSE], tolerance = 1e-5)
  })
}

test_that("functional batch_norm after a conv: batch-independent predictions", {
  set.seed(3L)
  n <- 24L
  x <- array(rnorm(n * 6 * 6 * 2, mean = 3), dim = c(n, 6, 6, 2))
  y <- matrix(0, n, 2); y[cbind(seq_len(n), sample(1:2, n, TRUE))] <- 1
  inp <- ggml_input(shape = c(6L, 6L, 2L))
  cv  <- inp |> ggml_layer_conv_2d(3L, c(3L, 3L))
  bn  <- cv |> ggml_layer_batch_norm()
  out <- bn |> ggml_layer_flatten() |> ggml_layer_dense(2L, activation = "softmax")
  m <- ggml_compile(ggml_model(inp, out), optimizer = "adam",
                    loss = "categorical_crossentropy", backend = "cpu")
  m <- ggml_fit(m, x, y, epochs = 2L, batch_size = 8L, verbose = 0L)

  rv <- fbn_get(m, bn, "running_var")
  expect_length(rv, 3L)
  expect_true(all(is.finite(rv)) && all(rv > 0))
  expect_false(all(fbn_get(m, bn, "running_mean") == 0))

  p  <- ggml_predict(m, x, batch_size = 8L)
  p1 <- ggml_predict(m, x[1:3, , , , drop = FALSE], batch_size = 3L)
  expect_equal(p1, p[1:3, , drop = FALSE], tolerance = 1e-5)
})

test_that("functional batch_norm on one branch of a multi-input model is calibrated", {
  d  <- fbn_data()
  x2 <- matrix(rnorm(nrow(d$x) * 3L), nrow(d$x), 3L)
  i1 <- ggml_input(shape = 4L); i2 <- ggml_input(shape = 3L)
  bn <- i1 |> ggml_layer_batch_norm()
  out <- ggml_layer_concatenate(list(bn, i2 |> ggml_layer_dense(4L))) |>
    ggml_layer_dense(2L)
  m <- ggml_compile(ggml_model(list(i1, i2), out), loss = "mse", backend = "cpu")
  m <- ggml_fit(m, list(d$x, x2), d$y[, 1:2], epochs = 2L, batch_size = 32L,
                verbose = 0L)
  expect_equal(fbn_get(m, bn, "running_mean"), colMeans(d$x), tolerance = 1e-4)
  expect_equal(fbn_get(m, bn, "running_var"), pop_var(d$x), tolerance = 1e-3)
})

test_that("functional batch_norm survives save/load", {
  d   <- fbn_data()
  inp <- ggml_input(shape = 4L)
  out <- inp |> ggml_layer_batch_norm() |> ggml_layer_dense(2L)
  m <- ggml_compile(ggml_model(inp, out), loss = "mse", backend = "cpu")
  m <- ggml_fit(m, d$x, d$y[, 1:2], epochs = 2L, batch_size = 32L, verbose = 0L)
  p <- ggml_predict(m, d$x, batch_size = 32L)
  f <- tempfile(fileext = ".rds"); on.exit(unlink(f), add = TRUE)
  ggml_save_model(m, f)
  expect_no_warning(ml <- ggml_load_model(f, backend = "cpu"))
  expect_equal(ggml_predict(ml, d$x, batch_size = 32L), p, tolerance = 1e-5)
})

test_that("an old file (batch_norm was RMSNorm) loads as RMS with a warning", {
  d   <- fbn_data()
  inp <- ggml_input(shape = 4L)
  bn  <- inp |> ggml_layer_batch_norm()
  m <- ggml_compile(ggml_model(inp, bn), loss = "mse", backend = "cpu")
  m <- ggml_fit(m, d$x, d$y, epochs = 2L, batch_size = 32L, verbose = 0L)
  f <- tempfile(fileext = ".rds"); on.exit(unlink(f), add = TRUE)
  ggml_save_model(m, f)
  # what a file written before this change holds: gamma/beta, no statistics
  raw <- readRDS(f)
  raw$node_weights_data[[bn$id]]$running_mean <- NULL
  raw$node_weights_data[[bn$id]]$running_var  <- NULL
  raw$legacy_rms_bn <- NULL
  saveRDS(raw, f)

  expect_warning(ml <- ggml_load_model(f, backend = "cpu"), "RMS normalization")
  expect_identical(ml$legacy_rms_bn, bn$id)
  g <- raw$node_weights_data[[bn$id]]$gamma
  b <- raw$node_weights_data[[bn$id]]$beta
  ref <- d$x / sqrt(rowMeans(d$x^2) + 1e-5)          # per-sample RMS over features
  ref <- sweep(sweep(ref, 2, g, "*"), 2, b, "+")
  expect_equal(unname(ggml_predict(ml, d$x, batch_size = 32L)), unname(ref),
               tolerance = 1e-4)

  # re-saving keeps it RMS
  f2 <- tempfile(fileext = ".rds"); on.exit(unlink(f2), add = TRUE)
  ggml_save_model(ml, f2)
  expect_warning(ml2 <- ggml_load_model(f2, backend = "cpu"), "RMS normalization")
  expect_identical(ml2$legacy_rms_bn, bn$id)
})

test_that("ggml_trainer on a functional batch_norm: no warning, and $calibrate_bn sets the statistics", {
  d   <- fbn_data()
  inp <- ggml_input(shape = 4L)
  bn  <- inp |> ggml_layer_batch_norm()
  m <- ggml_compile(ggml_model(inp, bn), loss = "mse", backend = "cpu")
  expect_no_warning(tr <- ggml_trainer(m, batch_size = 32L))
  on.exit(tr$free(), add = TRUE)
  for (i in 1:3) tr$step(d$x[1:32, ], d$y[1:32, ])
  tr$calibrate_bn(d$x)
  mt <- tr$model()
  expect_equal(fbn_get(mt, bn, "running_mean"), colMeans(d$x), tolerance = 1e-4)
  expect_equal(fbn_get(mt, bn, "running_var"), pop_var(d$x), tolerance = 1e-3)
})
