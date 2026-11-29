# nn_from_ag(): ag_* modules as a sequential nn_* model.
#
# The main check is the round trip nn -> ag -> nn: the same weights (vector
# for vector) and the same predictions. It covers the table and every
# transposition in both directions. Then models built in ag_* directly, and
# the errors.

skip_if_no_gpu_nfa <- function() {
  if (!ggml_vulkan_available() || ggml_vulkan_device_count() < 1L)
    skip("no Vulkan device")
}

nfa_fit <- function(m, x, n_out, seed = 1L) {
  set.seed(seed)
  m <- ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
  y <- matrix(runif(dim(x)[1L] * n_out), dim(x)[1L], n_out)
  ggml_fit(m, x, y, epochs = 2, batch_size = min(8L, dim(x)[1L]), verbose = 0)
}
nfa_compile <- function(m) ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")

# Weights of a fitted model (tensors) by layer, as R vectors.
nfa_weights <- function(m) lapply(m$layers, function(l)
  lapply(Filter(Negate(is.null), l$weights), ggml_backend_tensor_get_data))

# nn -> ag -> nn: same layer types, the same weight vectors, the same predictions.
nfa_round_trip <- function(m, x, info) {
  m2 <- nn_from_ag(ag_from_nn(m))
  expect_identical(vapply(m2$layers, `[[`, "", "type"),
                   vapply(m$layers, `[[`, "", "type"), info = info)
  w1 <- nfa_weights(m)
  for (i in seq_along(m2$layers)) {
    wd <- m2$layers[[i]]$weights_data
    for (nm in names(wd)) {
      if (is.null(w1[[i]][[nm]])) next
      expect_equal(wd[[nm]], w1[[i]][[nm]], tolerance = 1e-6,
                   info = sprintf("%s: layer %d %s", info, i, nm))
    }
  }
  expect_equal(ggml_predict(nfa_compile(m2), x), ggml_predict(m, x),
               tolerance = 1e-5, ignore_attr = TRUE, info = info)
  invisible(m2)
}

test_that("round trip: dense / batch_norm / layer_norm / rms_norm / dropout", {
  ag_device("cpu")
  set.seed(41L)
  x <- matrix(rnorm(32 * 5), 32, 5)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(7L, activation = "relu", input_shape = 5L) |>
    ggml_layer_batch_norm() |>
    ggml_layer_dense(6L, activation = "silu") |>
    ggml_layer_layer_norm() |>
    ggml_layer_dropout(0.3) |>
    ggml_layer_dense(4L, activation = "tanh") |>
    ggml_layer_rms_norm() |>
    ggml_layer_dense(3L, activation = "softmax")
  m <- nfa_fit(m, x, 3L)
  m2 <- nfa_round_trip(m, x, "dense chain")
  expect_identical(m2$layers[[3L]]$config$activation, "silu")   # folded module
  expect_false(isTRUE(m2$layers[[5L]]$config$stochastic))      # nn dropout flag kept
  expect_identical(m2$input_shape, 5L)
})

test_that("round trip: conv_2d / max / global pooling / batch_norm per channel", {
  ag_device("cpu")
  set.seed(42L)
  N <- 8L; x <- array(rnorm(N * 9 * 7 * 2), c(N, 9L, 7L, 2L))
  for (gp in c("max", "avg")) {
    m <- ggml_model_sequential() |>
      ggml_layer_conv_2d(3L, kernel_size = c(3L, 3L), padding = "same",
                         activation = "relu", input_shape = c(9L, 7L, 2L)) |>
      ggml_layer_batch_norm() |>
      ggml_layer_max_pooling_2d(pool_size = c(2L, 2L)) |>
      ggml_layer_conv_2d(4L, kernel_size = c(2L, 1L))
    m <- if (gp == "max") ggml_layer_global_max_pooling_2d(m)
         else ggml_layer_global_average_pooling_2d(m)
    m <- m |> ggml_layer_dense(2L)
    m <- nfa_fit(m, x, 2L)
    nfa_round_trip(m, x, gp)
  }
})

test_that("round trip: conv_1d / lstm / gru / embedding", {
  ag_device("cpu")
  set.seed(43L)
  N <- 8L
  xs <- array(rnorm(N * 9 * 2), c(N, 9L, 2L))
  m1 <- ggml_model_sequential() |>
    ggml_layer_conv_1d(3L, 3L, activation = "relu", input_shape = c(9L, 2L)) |>
    ggml_layer_batch_norm() |>
    ggml_layer_lstm(4L, return_sequences = TRUE) |>
    ggml_layer_gru(3L) |>
    ggml_layer_dense(2L)
  m1 <- nfa_fit(m1, xs, 2L)
  nfa_round_trip(m1, xs, "conv_1d / lstm / gru")

  xe <- matrix(sample(0:6, N * 5, replace = TRUE), N, 5L)
  storage.mode(xe) <- "integer"
  m2 <- ggml_model_sequential() |>
    ggml_layer_embedding(7L, 4L, input_shape = 5L) |>
    ggml_layer_gru(3L, return_sequences = TRUE) |>
    ggml_layer_flatten() |>
    ggml_layer_dense(2L)
  m2 <- nfa_fit(m2, xe, 2L)
  nfa_round_trip(m2, xe, "embedding / gru")
})

test_that("a model built in ag_* predicts in nn_* what it computes in ag_*", {
  ag_device("cpu")
  set.seed(44L)
  N <- 6L
  net <- ag_sequential(ag_linear(4L, 8L, activation = "relu"),
                       ag_batch_norm(8L),
                       ag_linear(8L, 3L, activation = "softmax"))
  x <- matrix(rnorm(N * 4), N, 4L)
  ag_eval(net)
  ref <- t(as.matrix(ggmlR:::.ag_data(net$forward(ag_tensor(t(x))))))
  m <- nn_from_ag(net)
  expect_equal(ggml_predict(nfa_compile(m), x), ref, tolerance = 1e-5, ignore_attr = TRUE)

  # an ag conv with "same" padding (odd kernel), no bias
  C <- 2L; H <- 6L; W <- 5L
  conv <- ag_conv2d_layer(C, 3L, kernel_size = c(3L, 3L), in_hw = c(H, W),
                          padding = c(1L, 1L), bias = FALSE)
  net2 <- ag_sequential(conv, ag_linear(conv$out_features, 2L))
  xi <- array(rnorm(N * H * W * C), c(N, H, W, C))
  ag_eval(net2)
  ref2 <- t(as.matrix(ggmlR:::.ag_data(net2$forward(
    ag_tensor(matrix(aperm(xi, c(3, 2, 4, 1)), ncol = N))))))
  m2 <- nn_from_ag(net2)
  expect_identical(vapply(m2$layers, `[[`, "", "type"), c("conv_2d", "flatten", "dense"))
  expect_identical(m2$layers[[1L]]$config$padding, "same")
  expect_equal(ggml_predict(nfa_compile(m2), xi), ref2, tolerance = 1e-5, ignore_attr = TRUE)
})

test_that("nested ag_sequential is flattened; frozen modules give trainable = FALSE", {
  ag_device("cpu")
  inner <- ag_sequential(ag_linear(3L, 5L, activation = "tanh"), ag_dropout(0.2))
  net <- ag_sequential(inner, ag_linear(5L, 2L))
  for (p in inner$layers[[1L]]$parameters()) p$requires_grad <- FALSE
  m <- nn_from_ag(net)
  expect_identical(vapply(m$layers, `[[`, "", "type"), c("dense", "dropout", "dense"))
  expect_false(m$layers[[1L]]$trainable)
  expect_true(isTRUE(m$layers[[3L]]$trainable))
  expect_true(isTRUE(m$layers[[2L]]$config$stochastic))   # plain ag dropout: inverted
})

test_that("input_shape: inferred, checked, required when unknown", {
  ag_device("cpu")
  net <- ag_sequential(ag_linear(3L, 2L))
  expect_identical(nn_from_ag(net)$input_shape, 3L)
  expect_identical(nn_from_ag(net, input_shape = 3L)$input_shape, 3L)
  expect_error(nn_from_ag(net, input_shape = 4L), "disagrees")
  net2 <- ag_sequential(ag_dropout(0.1), ag_linear(3L, 2L))
  expect_error(nn_from_ag(net2), "input_shape")
  expect_identical(nn_from_ag(net2, input_shape = 3L)$input_shape, 3L)
})

test_that("unmappable modules are errors naming the module by its path", {
  ag_device("cpu")
  expect_error(nn_from_ag(list()), "ag_sequential")
  expect_error(nn_from_ag(ag_sequential(ag_lstm(3L, 4L))), "bare recurrent")
  expect_error(nn_from_ag(ag_sequential(ag_embedding(5L, 2L))), "bare recurrent")
  expect_error(nn_from_ag(ag_sequential(ag_linear(3L, 2L),
                                        ag_sequential(ag_linear(2L, 2L), ag_gru(2L, 2L)))),
               "module 2\\.2")
  # an activation folded twice
  m <- ggml_model_sequential() |>
    ggml_layer_dense(4L, activation = "silu", input_shape = 3L)
  m <- nfa_fit(m, matrix(rnorm(16 * 3), 16, 3), 4L)
  net <- ag_from_nn(m)
  net$layers[[3L]] <- net$layers[[2L]]                   # silu, silu
  expect_error(nn_from_ag(net), "already has activation")
  # a GRU with the PyTorch formula
  mg <- ggml_model_sequential() |> ggml_layer_gru(3L, input_shape = c(4L, 2L))
  mg <- nfa_fit(mg, array(rnorm(16 * 4 * 2), c(16L, 4L, 2L)), 3L)
  ng <- ag_from_nn(mg)
  ng$layers[[1L]]$inner$cell$reset_after <- TRUE
  expect_error(nn_from_ag(ng), "reset_after = TRUE")
  # dilation / padding that nn_* cannot express
  expect_error(nn_from_ag(ag_sequential(
    ag_conv2d_layer(1L, 2L, kernel_size = 3L, in_hw = c(5L, 5L), dilation = 2L))), "dilation")
  expect_error(nn_from_ag(ag_sequential(
    ag_conv2d_layer(1L, 2L, kernel_size = 3L, in_hw = c(5L, 5L), padding = 2L))), "padding")
  # a flat norm after an image
  expect_error(nn_from_ag(ag_sequential(
    ag_conv2d_layer(1L, 2L, kernel_size = 3L, in_hw = c(5L, 5L)), ag_layer_norm(18L))),
    "feature vector")
})

test_that("on the GPU: round trip from ag_* weights living on the device", {
  skip_if_no_gpu_nfa()
  on.exit(ag_device("cpu"), add = TRUE)
  set.seed(45L)
  N <- 8L; xs <- array(rnorm(N * 7 * 2), c(N, 7L, 2L))
  m <- ggml_model_sequential() |>
    ggml_layer_conv_1d(3L, 3L, activation = "relu", input_shape = c(7L, 2L)) |>
    ggml_layer_lstm(4L) |>
    ggml_layer_dense(2L)
  ag_device("cpu")
  m <- nfa_fit(m, xs, 2L)
  ref <- ggml_predict(m, xs)
  ag_device("gpu")
  net <- ag_from_nn(m)
  m2 <- nn_from_ag(net)
  ag_device("cpu")
  expect_equal(ggml_predict(nfa_compile(m2), xs), ref, tolerance = 1e-5, ignore_attr = TRUE)
})

# ---- one round trip per registry entry ------------------------------------
# Every entry of the internal translator registry must have a case here or be
# listed as one-way; a new entry without a case fails the coverage check.

nfa_cases <- list(
  dense = function() ggml_model_sequential() |>
    ggml_layer_dense(3L, activation = "relu", input_shape = 4L) |> ggml_layer_dense(2L),
  conv_2d = function() ggml_model_sequential() |>
    ggml_layer_conv_2d(2L, kernel_size = c(3L, 3L), padding = "same",
                       input_shape = c(5L, 4L, 2L)) |>
    ggml_layer_flatten() |> ggml_layer_dense(2L),
  max_pooling_2d = function() ggml_model_sequential() |>
    ggml_layer_conv_2d(2L, kernel_size = 2L, input_shape = c(6L, 5L, 1L)) |>
    ggml_layer_max_pooling_2d(c(2L, 2L)) |> ggml_layer_flatten() |> ggml_layer_dense(2L),
  global_max_pooling_2d = function() ggml_model_sequential() |>
    ggml_layer_conv_2d(2L, kernel_size = 2L, input_shape = c(5L, 4L, 1L)) |>
    ggml_layer_global_max_pooling_2d() |> ggml_layer_dense(2L),
  global_average_pooling_2d = function() ggml_model_sequential() |>
    ggml_layer_conv_2d(2L, kernel_size = 2L, input_shape = c(5L, 4L, 1L)) |>
    ggml_layer_global_average_pooling_2d() |> ggml_layer_dense(2L),
  conv_1d = function() ggml_model_sequential() |>
    ggml_layer_conv_1d(2L, 3L, input_shape = c(7L, 2L)) |>
    ggml_layer_flatten() |> ggml_layer_dense(2L),
  embedding = function() ggml_model_sequential() |>
    ggml_layer_embedding(6L, 3L, input_shape = 4L) |>
    ggml_layer_flatten() |> ggml_layer_dense(2L),
  lstm = function() ggml_model_sequential() |>
    ggml_layer_lstm(3L, input_shape = c(4L, 2L)) |> ggml_layer_dense(2L),
  gru = function() ggml_model_sequential() |>
    ggml_layer_gru(3L, return_sequences = TRUE, input_shape = c(4L, 2L)) |>
    ggml_layer_flatten() |> ggml_layer_dense(2L),
  batch_norm = function() ggml_model_sequential() |>
    ggml_layer_dense(4L, input_shape = 3L) |> ggml_layer_batch_norm() |> ggml_layer_dense(2L),
  layer_norm = function() ggml_model_sequential() |>
    ggml_layer_dense(4L, input_shape = 3L) |> ggml_layer_layer_norm() |> ggml_layer_dense(2L),
  rms_norm = function() ggml_model_sequential() |>
    ggml_layer_dense(4L, input_shape = 3L) |> ggml_layer_rms_norm() |> ggml_layer_dense(2L),
  dropout = function() ggml_model_sequential() |>
    ggml_layer_dense(4L, input_shape = 3L) |> ggml_layer_dropout(0.2) |> ggml_layer_dense(2L),
  .activation = function() ggml_model_sequential() |>
    ggml_layer_dense(4L, activation = "silu", input_shape = 3L) |> ggml_layer_dense(2L)
)
nfa_one_way <- c("flatten", "reshape")   # nn -> ag only: they become nothing

nfa_case_x <- function(m, N = 8L) {
  s <- m$input_shape
  if (identical(m$layers[[1L]]$type, "embedding")) {
    x <- matrix(sample(0:4, N * s, replace = TRUE), N, s)
    storage.mode(x) <- "integer"
    return(x)
  }
  if (length(s) == 1L) matrix(rnorm(N * s), N, s) else array(rnorm(N * prod(s)), c(N, s))
}

test_that("registry coverage: every entry has a round-trip case or is one-way", {
  reg <- names(ggmlR:::.AG_NN_REGISTRY)
  expect_setequal(reg, c(names(nfa_cases), nfa_one_way))
  # one-way entries are exactly those without an ag -> nn side
  no_back <- reg[vapply(ggmlR:::.AG_NN_REGISTRY, function(e) is.null(e$to_nn), logical(1))]
  expect_setequal(no_back, nfa_one_way)
})

test_that("registry: nn -> ag -> nn round trip for every entry", {
  ag_device("cpu")
  for (nm in names(nfa_cases)) {
    set.seed(50L)
    m <- nfa_cases[[nm]]()
    x <- nfa_case_x(m)
    m <- nfa_fit(m, x, 2L)
    nfa_round_trip(m, x, nm)
  }
})
