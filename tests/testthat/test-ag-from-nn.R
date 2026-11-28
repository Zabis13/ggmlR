# ag_from_nn(): a sequential nn_* model as ag_* modules.
#
# The converted model must compute what the nn_* model computes. Every
# comparison is against ggml_predict() on the same weights, in evaluation
# mode, with shapes chosen so a swapped axis cannot pass: in != out, H != W,
# kh != kw, C > 1, unequal strides.

skip_if_no_gpu_fn <- function() {
  if (!ggml_vulkan_available() || ggml_vulkan_device_count() < 1L)
    skip("no Vulkan device")
}

# Fit briefly on the CPU so the layers get weights (ggml_compile alone does
# not create them).
fn_fit <- function(m, x, n_out, seed = 1L) {
  set.seed(seed)
  m <- ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
  y <- matrix(runif(nrow(x) * n_out), nrow(x), n_out)
  ggml_fit(m, x, y, epochs = 2, batch_size = 8, verbose = 0)
}

# ag forward in eval mode, as [N, out] like ggml_predict().
fn_ag_predict <- function(net, x_ag) {
  ag_eval(net)
  t(as.matrix(ggmlR:::.ag_data(net$forward(ag_tensor(x_ag)))))
}

# nn conv input [N, H, W, C] -> ag columns, ggml order (W fastest, H, C).
fn_conv_x <- function(x) matrix(aperm(x, c(3, 2, 4, 1)), ncol = dim(x)[1L])

test_that("conv -> flatten -> dense: same function, asymmetric shapes", {
  ag_device("cpu")
  set.seed(11L)
  N <- 16L; H <- 7L; W <- 5L; C <- 2L
  x <- array(rnorm(N * H * W * C), c(N, H, W, C))
  for (pad in c("valid", "same")) {
    m <- ggml_model_sequential() |>
      ggml_layer_conv_2d(3L, kernel_size = c(3L, 2L), strides = c(1L, 2L),
                         padding = pad, activation = "relu",
                         input_shape = c(H, W, C)) |>
      ggml_layer_flatten() |>
      ggml_layer_dense(4L)
    m <- fn_fit(m, x, 4L)
    ref <- ggml_predict(m, x)
    got <- fn_ag_predict(ag_from_nn(m), fn_conv_x(x))
    expect_equal(dim(got), dim(ref), info = pad)
    expect_equal(got, ref, tolerance = 1e-4, ignore_attr = TRUE, info = pad)
  }
})

test_that("conv -> conv: a converted conv feeds the next one", {
  ag_device("cpu")
  set.seed(12L)
  N <- 8L; x <- array(rnorm(N * 6 * 9 * 3), c(N, 6L, 9L, 3L))
  m <- ggml_model_sequential() |>
    ggml_layer_conv_2d(4L, kernel_size = c(2L, 3L), activation = "tanh",
                       input_shape = c(6L, 9L, 3L)) |>
    ggml_layer_conv_2d(2L, kernel_size = c(3L, 1L), activation = "sigmoid") |>
    ggml_layer_flatten() |>
    ggml_layer_dense(3L)
  m <- fn_fit(m, x, 3L)
  expect_equal(fn_ag_predict(ag_from_nn(m), fn_conv_x(x)), ggml_predict(m, x),
               tolerance = 1e-4, ignore_attr = TRUE)
})

test_that("conv -> max_pool -> conv -> global pools: same function", {
  ag_device("cpu")
  set.seed(18L)
  N <- 8L; H <- 9L; W <- 7L; C <- 2L
  x <- array(rnorm(N * H * W * C), c(N, H, W, C))
  for (gp in c("max", "avg")) {
    m <- ggml_model_sequential() |>
      ggml_layer_conv_2d(3L, kernel_size = c(2L, 2L), activation = "relu",
                         input_shape = c(H, W, C)) |>
      ggml_layer_max_pooling_2d(pool_size = c(2L, 3L), strides = c(2L, 2L)) |>
      ggml_layer_conv_2d(4L, kernel_size = c(2L, 1L))
    m <- if (gp == "max") ggml_layer_global_max_pooling_2d(m)
         else ggml_layer_global_average_pooling_2d(m)
    m <- m |> ggml_layer_dense(2L)
    m <- fn_fit(m, x, 2L)
    expect_equal(fn_ag_predict(ag_from_nn(m), fn_conv_x(x)), ggml_predict(m, x),
                 tolerance = 1e-4, ignore_attr = TRUE, info = gp)
  }
})

test_that("dense chain with every supported activation", {
  ag_device("cpu")
  set.seed(13L)
  x <- matrix(rnorm(24 * 5), 24, 5)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(7L, activation = "relu", input_shape = 5L) |>
    ggml_layer_dense(6L, activation = "tanh") |>
    ggml_layer_dense(4L, activation = "silu") |>
    ggml_layer_dense(5L, activation = "sigmoid") |>
    ggml_layer_dense(3L, activation = "softmax")
  m <- fn_fit(m, x, 3L)
  got <- fn_ag_predict(ag_from_nn(m), t(x))
  expect_equal(got, ggml_predict(m, x), tolerance = 1e-5, ignore_attr = TRUE)
  # softmax over the features of each sample, as nn_* takes it
  expect_equal(rowSums(got), rep(1, 24), tolerance = 1e-6)
})

test_that("batch_norm, layer_norm, rms_norm and dropout (eval) match", {
  ag_device("cpu")
  set.seed(14L)
  x <- matrix(rnorm(32 * 6) * 3 + 1, 32, 6)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(8L, activation = "relu", input_shape = 6L) |>
    ggml_layer_batch_norm() |>
    ggml_layer_dense(7L) |>
    ggml_layer_layer_norm() |>
    ggml_layer_dropout(0.3) |>
    ggml_layer_dense(5L) |>
    ggml_layer_rms_norm() |>
    ggml_layer_dense(2L)
  m <- fn_fit(m, x, 2L)
  net <- ag_from_nn(m)
  expect_equal(fn_ag_predict(net, t(x)), ggml_predict(m, x),
               tolerance = 1e-4, ignore_attr = TRUE)
  # the calibrated running statistics came across
  bn <- net$layers[[2L]]
  expect_s3_class(bn, "ag_batch_norm")
  expect_equal(as.numeric(bn$running_mean),
               ggml_backend_tensor_get_data(m$layers[[2L]]$weights$running_mean),
               tolerance = 1e-6)
})

test_that("converted batch_norm and dropout keep their training semantics", {
  ag_device("cpu")
  # BN: in training the moving average starts from the copied statistics and
  # moves by momentum 0.1 toward the batch's; dropout drops about `rate` of
  # the entries and scales the rest by 1 / (1 - rate).
  set.seed(15L)
  x <- matrix(rnorm(32 * 4), 32, 4)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(6L, input_shape = 4L) |>
    ggml_layer_batch_norm() |>
    ggml_layer_dropout(0.25) |>
    ggml_layer_dense(2L)
  m <- fn_fit(m, x, 2L)
  net <- ag_from_nn(m)
  lin <- net$layers[[1L]]; bn <- net$layers[[2L]]; dp <- net$layers[[3L]]
  rm0 <- bn$running_mean
  h <- lin$forward(ag_tensor(t(x)))
  ag_train(net)
  bn$forward(h)
  expect_equal(bn$running_mean, 0.9 * rm0 + 0.1 * rowMeans(as.matrix(ggmlR:::.ag_data(h))),
               tolerance = 1e-6, ignore_attr = TRUE)

  ones <- ag_tensor(matrix(1, 50, 400))
  d <- as.matrix(ggmlR:::.ag_data(dp$forward(ones)))
  expect_equal(mean(d == 0), 0.25, tolerance = 0.02)
  expect_equal(unique(d[d != 0]), 1 / 0.75, tolerance = 1e-12)
})

test_that("an unfitted model converts its architecture; trainable = FALSE freezes", {
  ag_device("cpu")
  m <- ggml_model_sequential() |>
    ggml_layer_dense(5L, activation = "relu", input_shape = 3L, trainable = FALSE) |>
    ggml_layer_dense(2L)
  net <- ag_from_nn(m)
  out <- net$forward(ag_tensor(matrix(rnorm(12), 3, 4)))
  expect_equal(dim(as.matrix(ggmlR:::.ag_data(out))), c(2L, 4L))
  p <- net$parameters()
  expect_false(p$layer1_W$requires_grad)
  expect_false(p$layer1_b$requires_grad)
  expect_true(p$layer2_W$requires_grad)
})

test_that("unsupported layers and activations are errors naming the layer", {
  ag_device("cpu")
  conv_in <- function() ggml_model_sequential() |>
    ggml_layer_conv_2d(2L, kernel_size = 2L, input_shape = c(5L, 5L, 1L))
  expect_error(ag_from_nn(ggml_model_sequential() |>
                            ggml_layer_conv_1d(2L, 3L, input_shape = c(10L, 2L))),
               "conv_1d")
  expect_error(ag_from_nn(conv_in() |> ggml_layer_batch_norm()),
               "feature vector")
  expect_error(ag_from_nn(ggml_model_sequential() |>
                            ggml_layer_dense(3L, activation = "gelu", input_shape = 2L)),
               "gelu")
  expect_error(ag_from_nn(ggml_model_sequential() |>
                            ggml_layer_conv_2d(2L, 2L, activation = "softmax",
                                               input_shape = c(4L, 4L, 1L))),
               "softmax")
  expect_error(ag_from_nn(list()), "ggml_model_sequential")
})

test_that("a mixed model trains: gradients through the converted part, weights move", {
  ag_device("cpu")
  set.seed(16L)
  x <- matrix(rnorm(16 * 4), 16, 4)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(6L, activation = "tanh", input_shape = 4L) |>
    ggml_layer_layer_norm()
  m <- fn_fit(m, x, 6L)
  mixed <- ag_sequential(ag_from_nn(m), ag_linear(6L, 2L))
  W1 <- mixed$parameters()[[1L]]
  expect_true(ag_gradcheck(
    function(ins) ag_mse_loss(mixed$forward(ag_tensor(t(x[1:4, ]))), matrix(0.5, 2, 4)),
    inputs = list(W1 = W1), atol = 1e-4, quiet = TRUE))

  before <- lapply(mixed$parameters(), function(p) as.matrix(ggmlR:::.ag_data(p)))
  opt <- optimizer_adam(mixed$parameters(), lr = 0.01)
  y <- matrix(runif(32), 2, 16)
  for (k in 1:5) {
    with_grad_tape({ loss <- ag_mse_loss(mixed$forward(ag_tensor(t(x))), y) })
    opt$step(backward(loss)); opt$zero_grad()
  }
  after <- lapply(mixed$parameters(), function(p) as.matrix(ggmlR:::.ag_data(p)))
  moved <- vapply(names(before), function(nm) max(abs(after[[nm]] - before[[nm]])) > 0,
                  logical(1))
  expect_true(all(moved), info = paste(names(moved)[!moved], collapse = ", "))
})

test_that("on the GPU the converted model matches ggml_predict", {
  skip_if_no_gpu_fn()
  on.exit(ag_device("cpu"), add = TRUE)
  old <- ag_matmul_precision("f32"); on.exit(ag_matmul_precision(old), add = TRUE)
  set.seed(17L)
  N <- 16L; x <- array(rnorm(N * 7 * 5 * 2), c(N, 7L, 5L, 2L))
  m <- ggml_model_sequential() |>
    ggml_layer_conv_2d(3L, kernel_size = c(3L, 2L), activation = "relu",
                       input_shape = c(7L, 5L, 2L)) |>
    ggml_layer_flatten() |>
    ggml_layer_dense(6L, activation = "relu") |>
    ggml_layer_batch_norm() |>
    ggml_layer_dense(3L)
  ag_device("cpu")
  m <- fn_fit(m, x, 3L)
  ref <- ggml_predict(m, x)
  ag_device("gpu")
  got <- fn_ag_predict(ag_from_nn(m), fn_conv_x(x))
  expect_equal(got, ref, tolerance = 1e-4, ignore_attr = TRUE)
})
