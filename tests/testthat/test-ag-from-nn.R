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
  ggml_fit(m, x, y, epochs = 2, batch_size = min(8L, dim(x)[1L]), verbose = 0)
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

# nn sequence input [N, L, C] -> ag columns, C fastest (ggml [C, L, N]).
fn_seq_x <- function(x) matrix(aperm(x, c(3, 2, 1)), ncol = dim(x)[1L])

test_that("conv_1d -> flatten -> dense: same function, valid/same, strides", {
  ag_device("cpu")
  set.seed(21L)
  N <- 16L; L <- 11L; C <- 3L
  x <- array(rnorm(N * L * C), c(N, L, C))
  for (pad in c("valid", "same")) for (s in c(1L, 2L)) {
    m <- ggml_model_sequential() |>
      ggml_layer_conv_1d(4L, 3L, strides = s, padding = pad, activation = "relu",
                         input_shape = c(L, C)) |>
      ggml_layer_conv_1d(2L, 3L, activation = "tanh") |>
      ggml_layer_flatten() |>
      ggml_layer_dense(5L)
    m <- fn_fit(m, x, 5L)
    info <- paste(pad, s)
    ref <- ggml_predict(m, x)
    got <- fn_ag_predict(ag_from_nn(m), fn_seq_x(x))
    expect_equal(dim(got), dim(ref), info = info)
    expect_equal(got, ref, tolerance = 1e-4, ignore_attr = TRUE, info = info)
    # batch = 1
    got1 <- fn_ag_predict(ag_from_nn(m), fn_seq_x(x[1L, , , drop = FALSE]))
    expect_equal(as.vector(got1), as.vector(ref[1L, ]), tolerance = 1e-4, info = info)
  }
})

test_that("batch_norm after conv_1d and after conv_2d: per channel, same function", {
  ag_device("cpu")
  set.seed(22L)
  N <- 16L
  xs <- array(rnorm(N * 9 * 2), c(N, 9L, 2L))
  m1 <- ggml_model_sequential() |>
    ggml_layer_conv_1d(3L, 3L, input_shape = c(9L, 2L)) |>
    ggml_layer_batch_norm() |>
    ggml_layer_flatten() |>
    ggml_layer_dense(4L)
  m1 <- fn_fit(m1, xs, 4L)
  expect_equal(fn_ag_predict(ag_from_nn(m1), fn_seq_x(xs)), ggml_predict(m1, xs),
               tolerance = 1e-4, ignore_attr = TRUE)

  xi <- array(rnorm(N * 6 * 5 * 2), c(N, 6L, 5L, 2L))
  m2 <- ggml_model_sequential() |>
    ggml_layer_conv_2d(3L, kernel_size = c(2L, 3L), input_shape = c(6L, 5L, 2L)) |>
    ggml_layer_batch_norm() |>
    ggml_layer_flatten() |>
    ggml_layer_dense(4L)
  m2 <- fn_fit(m2, xi, 4L)
  expect_equal(fn_ag_predict(ag_from_nn(m2), fn_conv_x(xi)), ggml_predict(m2, xi),
               tolerance = 1e-4, ignore_attr = TRUE)
})

test_that("embedding first: -> flatten -> dense and -> conv_1d, same function", {
  ag_device("cpu")
  set.seed(23L)
  N <- 16L; seq_len <- 6L; V <- 9L; D <- 4L
  x <- matrix(sample(0:(V - 1L), N * seq_len, replace = TRUE), N, seq_len)
  x[1L, ] <- 0L; x[2L, ] <- V - 1L      # both ends of the 0-based vocabulary
  storage.mode(x) <- "integer"
  m1 <- ggml_model_sequential() |>
    ggml_layer_embedding(V, D, input_shape = seq_len) |>
    ggml_layer_flatten() |>
    ggml_layer_dense(3L)
  m2 <- ggml_model_sequential() |>
    ggml_layer_embedding(V, D, input_shape = seq_len) |>
    ggml_layer_conv_1d(2L, 3L, activation = "relu") |>
    ggml_layer_flatten() |>
    ggml_layer_dense(3L)
  for (m in list(m1, m2)) {
    m <- fn_fit(m, x, 3L)
    expect_equal(fn_ag_predict(ag_from_nn(m), t(x)), ggml_predict(m, x),
                 tolerance = 1e-4, ignore_attr = TRUE)
  }
})

test_that("converted conv_1d / channel batch_norm / embedding train: gradients", {
  ag_device("cpu")
  set.seed(24L)
  N <- 4L
  xs <- array(rnorm(N * 7 * 2), c(N, 7L, 2L))
  m <- ggml_model_sequential() |>
    ggml_layer_conv_1d(3L, 3L, input_shape = c(7L, 2L)) |>
    ggml_layer_batch_norm() |>
    ggml_layer_flatten() |>
    ggml_layer_dense(2L)
  m <- fn_fit(m, xs, 2L)
  net <- ag_from_nn(m)
  ps <- net$parameters()
  expect_true(length(ps) >= 6L)       # conv W, b; bn gamma, beta; dense W, b
  for (nm in names(ps)[1:4]) {
    expect_true(ag_gradcheck(
      function(ins) ag_mse_loss(net$forward(ag_tensor(fn_seq_x(xs))), matrix(0.5, 2, N)),
      inputs = ps[nm], atol = 1e-3, quiet = TRUE), info = nm)
  }

  x <- matrix(sample(0:4, N * 3, replace = TRUE), N, 3L)
  me <- ggml_model_sequential() |>
    ggml_layer_embedding(5L, 2L, input_shape = 3L) |>
    ggml_layer_flatten() |>
    ggml_layer_dense(2L)
  storage.mode(x) <- "integer"
  me <- fn_fit(me, x, 2L)
  ne <- ag_from_nn(me)
  E <- ne$parameters()[1L]
  expect_true(ag_gradcheck(
    function(ins) ag_mse_loss(ne$forward(t(x)), matrix(0.5, 2, N)),
    inputs = E, atol = 1e-3, quiet = TRUE))
})

test_that("unsupported layers and activations are errors naming the layer", {
  ag_device("cpu")
  seq_in <- function() ggml_model_sequential() |>
    ggml_layer_conv_1d(2L, 3L, input_shape = c(10L, 2L))
  expect_error(ag_from_nn(seq_in() |> ggml_layer_permute(c(2L, 1L))), "permute")
  expect_error(ag_from_nn(seq_in() |> ggml_layer_layer_norm()), "feature vector")
  expect_error(ag_from_nn(seq_in() |> ggml_layer_conv_1d(2L, 3L, activation = "softmax")),
               "softmax")
  expect_error(ag_from_nn(ggml_model_sequential() |>
                            ggml_layer_dense(4L, input_shape = 3L) |>
                            ggml_layer_embedding(5L, 2L)),
               "first layer")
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

test_that("on the GPU conv_1d, channel batch_norm and embedding match ggml_predict", {
  skip_if_no_gpu_fn()
  on.exit(ag_device("cpu"), add = TRUE)
  old <- ag_matmul_precision("f32"); on.exit(ag_matmul_precision(old), add = TRUE)
  set.seed(25L)
  N <- 16L
  xs <- array(rnorm(N * 10 * 3), c(N, 10L, 3L))
  m1 <- ggml_model_sequential() |>
    ggml_layer_conv_1d(4L, 3L, strides = 2L, padding = "same", activation = "relu",
                       input_shape = c(10L, 3L)) |>
    ggml_layer_batch_norm() |>
    ggml_layer_flatten() |>
    ggml_layer_dense(3L)
  xi <- array(rnorm(N * 6 * 5 * 2), c(N, 6L, 5L, 2L))
  m2 <- ggml_model_sequential() |>
    ggml_layer_conv_2d(3L, kernel_size = c(2L, 3L), input_shape = c(6L, 5L, 2L)) |>
    ggml_layer_batch_norm() |>
    ggml_layer_flatten() |>
    ggml_layer_dense(3L)
  xe <- matrix(sample(0:6, N * 5, replace = TRUE), N, 5L)
  storage.mode(xe) <- "integer"
  m3 <- ggml_model_sequential() |>
    ggml_layer_embedding(7L, 4L, input_shape = 5L) |>
    ggml_layer_conv_1d(2L, 3L) |>
    ggml_layer_flatten() |>
    ggml_layer_dense(3L)
  cases <- list(list(m1, xs, fn_seq_x(xs)), list(m2, xi, fn_conv_x(xi)),
                list(m3, xe, t(xe)))
  for (k in seq_along(cases)) {
    cs <- cases[[k]]
    ag_device("cpu")
    m <- fn_fit(cs[[1L]], cs[[2L]], 3L)
    ref <- ggml_predict(m, cs[[2L]])
    ag_device("gpu")
    got <- fn_ag_predict(ag_from_nn(m), cs[[3L]])
    expect_equal(got, ref, tolerance = 1e-4, ignore_attr = TRUE, info = k)
  }
})

# ---- lstm / gru ----------------------------------------------------------

# The full sweep (T = 1, 5, 12 x return_sequences x both types x CPU / GPU,
# gradcheck of every weight) is inst/scripts/check_ag_nn_convert.R.
test_that("lstm / gru: same function, last h and sequences, batch 1", {
  ag_device("cpu")
  set.seed(31L)
  inp <- 3L; U <- 4L; T_ <- 5L
  for (cs in list(c("lstm", FALSE), c("gru", TRUE))) {
    type <- cs[1L]; rs <- as.logical(cs[2L]); N <- 8L
    x <- array(rnorm(N * T_ * inp), c(N, T_, inp))
    layer <- if (type == "lstm") ggml_layer_lstm else ggml_layer_gru
    m <- ggml_model_sequential() |>
      layer(U, return_sequences = rs, input_shape = c(T_, inp))
    if (rs) m <- ggml_layer_flatten(m)
    m <- m |> ggml_layer_dense(2L)
    m <- fn_fit(m, x, 2L)
    info <- sprintf("%s T=%d rs=%s", type, T_, rs)
    ref <- ggml_predict(m, x)
    net <- ag_from_nn(m)
    expect_equal(fn_ag_predict(net, fn_seq_x(x)), ref, tolerance = 1e-4,
                 ignore_attr = TRUE, info = info)
    # batch = 1
    got1 <- fn_ag_predict(net, fn_seq_x(x[1L, , , drop = FALSE]))
    expect_equal(as.vector(got1), as.vector(ref[1L, ]), tolerance = 1e-4, info = info)
  }
})

test_that("conv_1d -> lstm / gru stack converts as a whole", {
  ag_device("cpu")
  set.seed(32L)
  N <- 8L; x <- array(rnorm(N * 9 * 2), c(N, 9L, 2L))
  m <- ggml_model_sequential() |>
    ggml_layer_conv_1d(3L, 3L, activation = "relu", input_shape = c(9L, 2L)) |>
    ggml_layer_lstm(4L, return_sequences = TRUE) |>
    ggml_layer_gru(3L) |>
    ggml_layer_dense(2L)
  m <- fn_fit(m, x, 2L)
  expect_equal(fn_ag_predict(ag_from_nn(m), fn_seq_x(x)), ggml_predict(m, x),
               tolerance = 1e-4, ignore_attr = TRUE)
})

test_that("ag_gru(reset_after = FALSE) is the reset-before formula", {
  ag_device("cpu")
  set.seed(33L)
  inp <- 3L; H <- 4L; B <- 2L
  cell <- ag_gru_cell(inp, H, init = "torch", reset_after = FALSE)
  expect_false(cell$reset_after)
  x <- matrix(rnorm(inp * B), inp, B); h <- matrix(rnorm(H * B), H, B)
  got <- as.matrix(ggmlR:::.ag_data(cell$forward(ag_tensor(x), list(h = ag_tensor(h)))$h))
  Wi <- as.matrix(ggmlR:::.ag_data(cell$weight_ih)); Wh <- as.matrix(ggmlR:::.ag_data(cell$weight_hh))
  bi <- as.vector(ggmlR:::.ag_data(cell$bias_ih)); bh <- as.vector(ggmlR:::.ag_data(cell$bias_hh))
  sg <- function(v) 1 / (1 + exp(-v))
  r <- seq_len(H); z <- H + r; n <- 2L * H + r
  rg <- sg(Wi[r, ] %*% x + bi[r] + Wh[r, ] %*% h + bh[r])
  zg <- sg(Wi[z, ] %*% x + bi[z] + Wh[z, ] %*% h + bh[z])
  ng <- tanh(Wi[n, ] %*% x + bi[n] + Wh[n, ] %*% (rg * h) + bh[n])
  expect_equal(got, (1 - zg) * ng + zg * h, tolerance = 1e-6, ignore_attr = TRUE)
  # the default is unchanged: reset after the product
  cell2 <- ag_gru_cell(inp, H, init = "torch")
  expect_true(cell2$reset_after)
  expect_error(ag_gru_cell(inp, H, reset_after = NA), "reset_after")
  expect_output(print(cell), "reset_after=FALSE")
})

test_that("converted lstm / gru train: gradients match finite differences", {
  ag_device("cpu")
  set.seed(34L)
  N <- 3L; T_ <- 4L; inp <- 2L
  x <- array(rnorm(N * T_ * inp), c(N, T_, inp))
  for (type in c("lstm", "gru")) {
    layer <- if (type == "lstm") ggml_layer_lstm else ggml_layer_gru
    m <- ggml_model_sequential() |>
      layer(3L, input_shape = c(T_, inp)) |>
      ggml_layer_dense(2L)
    m <- fn_fit(m, x, 2L)
    net <- ag_from_nn(m)
    ps <- net$parameters()
    nm <- names(ps)[2L]               # weight_hh: through every step
    expect_true(ag_gradcheck(
      function(ins) ag_mse_loss(net$forward(ag_tensor(fn_seq_x(x))), matrix(0.5, 2, N)),
      inputs = ps[nm], atol = 1e-3, quiet = TRUE), info = paste(type, nm))
  }
})

test_that("on the GPU a converted gru (sequences) matches ggml_predict", {
  skip_if_no_gpu_fn()
  on.exit(ag_device("cpu"), add = TRUE)
  old <- ag_matmul_precision("f32"); on.exit(ag_matmul_precision(old), add = TRUE)
  set.seed(35L)
  N <- 8L; T_ <- 6L; inp <- 3L
  x <- array(rnorm(N * T_ * inp), c(N, T_, inp))
  m <- ggml_model_sequential() |>
    ggml_layer_gru(4L, return_sequences = TRUE, input_shape = c(T_, inp)) |>
    ggml_layer_flatten() |>
    ggml_layer_dense(2L)
  ag_device("cpu")
  m <- fn_fit(m, x, 2L)
  ref <- ggml_predict(m, x)
  ag_device("gpu")
  expect_equal(fn_ag_predict(ag_from_nn(m), fn_seq_x(x)), ref, tolerance = 1e-4,
               ignore_attr = TRUE)
})

test_that("a model loaded by ggml_load_model() converts with its weights (sequential)", {
  ag_device("cpu")
  set.seed(36L)
  N <- 8L; x <- array(rnorm(N * 6 * 2), c(N, 6L, 2L))
  m <- ggml_model_sequential() |>
    ggml_layer_conv_1d(3L, 3L, activation = "relu", input_shape = c(6L, 2L)) |>
    ggml_layer_lstm(4L) |>
    ggml_layer_dense(5L) |>
    ggml_layer_batch_norm() |>
    ggml_layer_dense(2L)
  m <- fn_fit(m, x, 2L)
  path <- tempfile(fileext = ".rds"); on.exit(unlink(path), add = TRUE)
  ggml_save_model(m, path)
  ml <- ggml_load_model(path, backend = "cpu")      # R vectors, no tensors yet
  ref <- ggml_predict(ml, x)
  expect_equal(fn_ag_predict(ag_from_nn(ml), fn_seq_x(x)), ref, tolerance = 1e-4,
               ignore_attr = TRUE)
  # and the way back keeps them
  m2 <- ggml_compile(nn_from_ag(ag_from_nn(ml)), optimizer = "adam", loss = "mse",
                     backend = "cpu")
  expect_equal(ggml_predict(m2, x), ref, tolerance = 1e-5, ignore_attr = TRUE)
})
