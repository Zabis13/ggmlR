# ag_from_nn() on functional models (ggml_model): one input, one output,
# add / concatenate merges, shared layers. Every topology is checked against
# ggml_predict() on the same weights; shapes are asymmetric so a swapped order
# cannot pass.

skip_if_no_gpu_fnf <- function() {
  if (!ggml_vulkan_available() || ggml_vulkan_device_count() < 1L)
    skip("no Vulkan device")
}
fnf_fit <- function(m, x, n_out) {
  set.seed(1L)
  m <- ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
  y <- matrix(runif(dim(x)[1L] * n_out), dim(x)[1L], n_out)
  ggml_fit(m, x, y, epochs = 2, batch_size = min(8L, dim(x)[1L]), verbose = 0)
}
fnf_pred <- function(net, xa) {
  ag_eval(net)
  t(as.matrix(ggmlR:::.ag_data(net$forward(ag_tensor(xa)))))
}
fnf_ids <- function(ps) vapply(ps, function(p) as.character(p$id), character(1))

# residual: d1 read by d2 and by the add (two consumers)
fnf_residual <- function() {
  inp <- ggml_input(shape = 4L)
  d1  <- inp |> ggml_layer_dense(6L, activation = "relu")
  d2  <- d1 |> ggml_layer_dense(6L)
  out <- ggml_layer_add(list(d1, d2)) |> ggml_layer_dense(3L)
  ggml_model(inputs = inp, outputs = out)
}

test_that("residual block (dense + add): same function, add / input not in parameters()", {
  ag_device("cpu")
  set.seed(61L)
  x <- matrix(rnorm(16 * 4), 16, 4)
  m <- fnf_fit(fnf_residual(), x, 3L)
  net <- ag_from_nn(m)
  expect_s3_class(net, "ag_graph_from_nn")
  expect_equal(fnf_pred(net, t(x)), ggml_predict(m, x), tolerance = 1e-4, ignore_attr = TRUE)
  expect_length(net$parameters(), 6L)            # three dense layers, W and b each
})

test_that("concatenate keeps the order of its inputs (asymmetric widths)", {
  ag_device("cpu")
  set.seed(62L)
  inp <- ggml_input(shape = 5L)
  a <- inp |> ggml_layer_dense(3L, activation = "tanh")
  b <- inp |> ggml_layer_dense(7L, activation = "relu")
  out <- ggml_layer_concatenate(list(b, a)) |> ggml_layer_dense(2L)
  m <- ggml_model(inputs = inp, outputs = out)
  x <- matrix(rnorm(16 * 5), 16, 5)
  m <- fnf_fit(m, x, 2L)
  net <- ag_from_nn(m)
  expect_equal(fnf_pred(net, t(x)), ggml_predict(m, x),
               tolerance = 1e-4, ignore_attr = TRUE)
  # both branches grow from the input, so nn names them alike: still every
  # weight listed, once (two branches + head, W and b each)
  ps <- net$parameters()
  expect_length(ps, 6L)
  expect_false(anyDuplicated(fnf_ids(ps)) > 0L)
})

test_that("a shared layer is one set of weights: listed once, same function", {
  ag_device("cpu")
  set.seed(63L)
  inp <- ggml_input(shape = 4L)
  s   <- ggml_dense(4L, activation = "tanh")
  h1  <- ggml_apply(inp, s)
  h2  <- ggml_apply(h1, s)
  out <- h2 |> ggml_layer_dense(2L)
  m <- ggml_model(inputs = inp, outputs = out)
  x <- matrix(rnorm(16 * 4), 16, 4)
  m <- fnf_fit(m, x, 2L)
  net <- ag_from_nn(m)
  ps <- net$parameters()
  expect_length(ps, 4L)                          # shared dense (W, b) + head (W, b)
  expect_false(anyDuplicated(fnf_ids(ps)) > 0L)
  expect_equal(fnf_pred(net, t(x)), ggml_predict(m, x), tolerance = 1e-4, ignore_attr = TRUE)
  # the shared weight gets one gradient from both uses
  W <- ps[1L]
  expect_true(ag_gradcheck(
    function(ins) ag_mse_loss(net$forward(ag_tensor(t(x[1:4, ]))), matrix(0.5, 2, 4)),
    inputs = W, atol = 1e-3, quiet = TRUE))
})

test_that("residual block with convolutions: same function", {
  ag_device("cpu")
  set.seed(64L)
  N <- 8L; H <- 6L; W <- 5L; C <- 2L
  inp <- ggml_input(shape = c(H, W, C))
  c1 <- inp |> ggml_layer_conv_2d(3L, kernel_size = c(3L, 3L), padding = "same",
                                  activation = "relu")
  c2 <- c1 |> ggml_layer_conv_2d(3L, kernel_size = c(3L, 3L), padding = "same")
  out <- ggml_layer_add(list(c1, c2)) |> ggml_layer_flatten() |> ggml_layer_dense(2L)
  m <- ggml_model(inputs = inp, outputs = out)
  x <- array(rnorm(N * H * W * C), c(N, H, W, C))
  m <- fnf_fit(m, x, 2L)
  expect_equal(fnf_pred(ag_from_nn(m), matrix(aperm(x, c(3, 2, 4, 1)), ncol = N)),
               ggml_predict(m, x), tolerance = 1e-4, ignore_attr = TRUE)
})

test_that("ag_train / ag_eval reach the layers inside, also through ag_sequential", {
  ag_device("cpu")
  inp <- ggml_input(shape = 3L)
  out <- inp |> ggml_layer_dense(4L) |> ggml_layer_batch_norm() |> ggml_layer_dense(2L)
  net <- ag_from_nn(ggml_model(inputs = inp, outputs = out))
  bn <- Filter(function(m) inherits(m, "ag_batch_norm"),
               unlist(lapply(net$owners, `[[`, "mods"), recursive = FALSE))[[1L]]
  ag_eval(net);  expect_false(bn$training)
  ag_train(net); expect_true(bn$training)
  outer <- ag_sequential(net, ag_linear(2L, 1L))
  ag_eval(outer); expect_false(bn$training)
})

test_that("errors name the node; unsupported topologies are refused", {
  ag_device("cpu")
  i1 <- ggml_input(shape = 3L); i2 <- ggml_input(shape = 3L)
  two <- ggml_model(inputs = list(i1, i2),
                    outputs = ggml_layer_add(list(i1, i2)) |> ggml_layer_dense(2L))
  expect_error(ag_from_nn(two), "2 input")

  inp <- ggml_input(shape = 4L)
  a <- inp |> ggml_layer_dense(3L, name = "left"); b <- inp |> ggml_layer_dense(5L)
  bad <- ggml_model(inputs = inp, outputs = ggml_layer_add(list(a, b)))
  expect_error(ag_from_nn(bad), "node '.*' \\(node_[0-9]+, add\\).*must be equal")

  img <- ggml_input(shape = c(4L, 4L, 1L))
  c1 <- img |> ggml_layer_conv_2d(2L, kernel_size = 2L)
  c2 <- img |> ggml_layer_conv_2d(2L, kernel_size = 2L)
  cat_img <- ggml_model(inputs = img, outputs = ggml_layer_concatenate(list(c1, c2), axis = -1L))
  expect_error(ag_from_nn(cat_img), "feature vectors")

  expect_error(nn_from_ag(ag_sequential(ag_from_nn(fnf_residual()))), "functional model")
})

test_that("on the GPU residual and concatenate graphs match ggml_predict", {
  skip_if_no_gpu_fnf()
  on.exit(ag_device("cpu"), add = TRUE)
  old <- ag_matmul_precision("f32"); on.exit(ag_matmul_precision(old), add = TRUE)
  set.seed(65L)
  x <- matrix(rnorm(16 * 4), 16, 4)
  ag_device("cpu")
  m <- fnf_fit(fnf_residual(), x, 3L)
  ref <- ggml_predict(m, x)
  ag_device("gpu")
  expect_equal(fnf_pred(ag_from_nn(m), t(x)), ref, tolerance = 1e-4, ignore_attr = TRUE)
})

test_that("a model loaded by ggml_load_model() converts with its weights (functional)", {
  ag_device("cpu")
  set.seed(66L)
  x <- matrix(rnorm(16 * 4), 16, 4)
  m <- fnf_fit(fnf_residual(), x, 3L)
  path <- tempfile(fileext = ".rds"); on.exit(unlink(path), add = TRUE)
  ggml_save_model(m, path)
  ml <- ggml_load_model(path, backend = "cpu")      # R vectors, no tensors yet
  ref <- ggml_predict(ml, x)
  expect_equal(fnf_pred(ag_from_nn(ml), t(x)), ref, tolerance = 1e-4, ignore_attr = TRUE)
})
