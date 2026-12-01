# ggml_copy_weights(): trained weights from one model into another of the same
# architecture, in memory.

cw_data <- function(n = 64L, p = 6L) {
  set.seed(11)
  x <- matrix(rnorm(n * p), n, p)
  list(x = x, y = matrix(x %*% seq_len(p) / p, ncol = 1L))
}

cw_seq <- function(seed, units = 16L, p = 6L) {
  set.seed(seed)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(units, activation = "relu", input_shape = p) |>
    ggml_layer_batch_norm() |>
    ggml_layer_dense(1L)
  ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
}

cw_fun <- function(seed, p = 6L) {
  set.seed(seed)
  inp    <- ggml_input(shape = p)
  shared <- ggml_dense(8L, activation = "relu")
  h   <- ggml_layer_add(list(inp |> ggml_apply(shared),
                             inp |> ggml_layer_dense(p) |> ggml_apply(shared)))
  out <- h |> ggml_layer_dense(1L)
  m <- ggml_model(inputs = inp, outputs = out)
  ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
}

test_that("sequential: the copy predicts like the source; the source is untouched", {
  d <- cw_data()
  a <- ggml_fit(cw_seq(1), d$x, d$y, epochs = 3L, batch_size = 16L, verbose = 0L)
  pa <- ggml_predict(a, d$x)
  b0 <- cw_seq(2)
  expect_false(isTRUE(all.equal(ggml_predict(b0, d$x), pa)))   # other init
  b <- ggml_copy_weights(a, b0)
  expect_equal(ggml_predict(b, d$x), pa, tolerance = 1e-6)
  # training the copy leaves the source alone
  b <- ggml_fit(b, d$x, d$y, epochs = 2L, batch_size = 16L, verbose = 0L)
  expect_false(isTRUE(all.equal(ggml_predict(b, d$x), pa)))
  expect_identical(ggml_predict(a, d$x), pa)
  # into a fitted target as well (its live tensors are replaced)
  c1 <- ggml_fit(cw_seq(3), d$x, d$y, epochs = 1L, batch_size = 16L, verbose = 0L)
  expect_equal(ggml_predict(ggml_copy_weights(a, c1), d$x), pa, tolerance = 1e-6)
})

test_that("functional with a shared layer: the copy predicts like the source", {
  d <- cw_data()
  a  <- ggml_fit(cw_fun(1), d$x, d$y, epochs = 3L, batch_size = 16L, verbose = 0L)
  pa <- ggml_predict(a, d$x)
  b  <- ggml_copy_weights(a, cw_fun(2))
  expect_equal(ggml_predict(b, d$x), pa, tolerance = 1e-6)
  b <- ggml_fit(b, d$x, d$y, epochs = 1L, batch_size = 16L, verbose = 0L)
  expect_identical(ggml_predict(a, d$x), pa)
})

test_that("a copied or loaded model saves its weights", {
  d <- cw_data()
  a  <- ggml_fit(cw_seq(1), d$x, d$y, epochs = 2L, batch_size = 16L, verbose = 0L)
  pa <- ggml_predict(a, d$x)
  tmp <- tempfile(fileext = ".rds"); tmp2 <- tempfile(fileext = ".rds")
  on.exit(unlink(c(tmp, tmp2)), add = TRUE)
  ggml_save_model(ggml_copy_weights(a, cw_seq(2)), tmp)
  expect_equal(ggml_predict(ggml_load_model(tmp, backend = "cpu"), d$x), pa,
               tolerance = 1e-6)
  # load -> save without a fit in between (used to write no weights)
  ggml_save_model(ggml_load_model(tmp, backend = "cpu"), tmp2)
  expect_equal(ggml_predict(ggml_load_model(tmp2, backend = "cpu"), d$x), pa,
               tolerance = 1e-6)
  # a loaded model is a valid source too
  l <- ggml_load_model(tmp, backend = "cpu")
  expect_equal(ggml_predict(ggml_copy_weights(l, cw_seq(3)), d$x), pa,
               tolerance = 1e-6)
})

test_that("a quantized target is quantized again from the copied weights", {
  d <- cw_data(p = 32L)
  a <- ggml_fit(cw_seq(1, units = 32L, p = 32L), d$x, d$y, epochs = 2L,
                batch_size = 16L, verbose = 0L)
  t <- ggml_fit(cw_seq(2, units = 32L, p = 32L), d$x, d$y, epochs = 1L,
                batch_size = 16L, verbose = 0L)
  t <- ggml_quantize_model(t, "q8_0")
  b <- ggml_copy_weights(a, t)
  expect_identical(b$compilation$weight_type, "q8_0")
  expect_equal(ggml_predict(b, d$x),
               ggml_predict(ggml_quantize_model(a, "q8_0"), d$x), tolerance = 1e-6)
})

test_that("mismatches stop with the layer named", {
  d <- cw_data()
  a <- ggml_fit(cw_seq(1), d$x, d$y, epochs = 1L, batch_size = 16L, verbose = 0L)
  expect_error(ggml_copy_weights(a, cw_fun(1)), "both be sequential")
  expect_error(ggml_copy_weights(a, list()), "sequential or functional")
  m2 <- ggml_model_sequential() |> ggml_layer_dense(16L, input_shape = 6L) |>
    ggml_layer_dense(1L)
  expect_error(ggml_copy_weights(a, m2), "3 layers, 'to' has 2")
  m3 <- ggml_model_sequential() |> ggml_layer_dense(16L, input_shape = 6L) |>
    ggml_layer_dropout(0.1) |> ggml_layer_dense(1L)
  expect_error(ggml_copy_weights(a, m3), "layer 2 is 'batch_norm'")
  # sizes: checked now against a fitted target, at first build otherwise
  big <- ggml_fit(cw_seq(2, units = 8L), d$x, d$y, epochs = 1L, batch_size = 16L,
                  verbose = 0L)
  expect_error(ggml_copy_weights(a, big), "layer 1: 'weight' has 96 values")
  expect_error(ggml_predict(ggml_copy_weights(a, cw_seq(2, units = 8L)), d$x))
  expect_error(ggml_copy_weights(cw_seq(4), cw_seq(5)), "no weights")
})
