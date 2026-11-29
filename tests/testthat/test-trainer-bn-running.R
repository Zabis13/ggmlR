# ggml_trainer updates batch_norm running statistics on every training step:
#   running = (1 - momentum) * running + momentum * batch
# (PyTorch convention, population variance, start at 0 / 1), computed on the
# host from the batch mean/variance tensors of the training graph. Not in
# $eval() / $predict(), not for frozen statistics; ggml_fit() keeps its exact
# post-training calibration.

tbn_backends <- function() {
  ok <- tryCatch(isTRUE(ggml_vulkan_available()) && ggml_vulkan_device_count() > 0,
                 error = function(e) FALSE)
  c("cpu", if (ok) "vulkan")
}

tbn_data <- function(n = 80L, d = 4L) {
  set.seed(31L)
  x <- sweep(sweep(matrix(rnorm(n * d), n, d), 2, c(1, 3, 0.5, 2), "*"),
             2, c(5, -2, 0, 10), "+")
  list(x = x, y = matrix(rnorm(n * 2L), n, 2L))
}

pop_var <- function(x) colMeans(x^2) - colMeans(x)^2

# Reference: the same updates in plain R, starting at 0 / 1.
ema_ref <- function(acts_list, m) {
  rm <- 0; rv <- 1
  for (a in acts_list) {
    rm <- (1 - m) * rm + m * colMeans(a)
    rv <- (1 - m) * rv + m * pop_var(a)
  }
  list(mean = rm, var = rv)
}

# The running statistics of the (single) batch_norm of a trainer's model.
tbn_stats <- function(mt) {
  get <- ggml_backend_tensor_get_data
  if (inherits(mt, "ggml_sequential_model")) {
    l <- Filter(function(l) identical(l$type, "batch_norm"), mt$layers)[[1]]
    list(mean = get(l$weights$running_mean), var = get(l$weights$running_var))
  } else {
    w <- Filter(function(w) !is.null(w$running_mean), mt[["node_weights"]])[[1]]
    list(mean = get(w$running_mean), var = get(w$running_var))
  }
}

# Functional: batch_norm straight on the input, so the batch statistics are
# those of the data. Sequential: a frozen dense layer first (a sequential model
# needs an input layer), so they are those of its fixed output.
tbn_model <- function(kind, backend, momentum = 0.2) {
  if (kind == "functional") {
    inp <- ggml_input(shape = 4L)
    out <- inp |> ggml_layer_batch_norm(momentum = momentum) |> ggml_layer_dense(2L)
    ggml_compile(ggml_model(inp, out), loss = "mse", backend = backend)
  } else {
    m <- ggml_model_sequential() |>
      ggml_layer_dense(4L, input_shape = 4L, trainable = FALSE) |>
      ggml_layer_batch_norm(momentum = momentum) |>
      ggml_layer_dense(2L)
    ggml_compile(m, loss = "mse", backend = backend)
  }
}

# What feeds the batch_norm for a batch xb.
tbn_acts <- function(kind, mt, xb) {
  if (kind == "functional") return(xb)
  head <- mt
  head$layers <- mt$layers[1L]
  ggml_predict(head, xb, batch_size = nrow(xb))
}

for (backend in tbn_backends()) for (kind in c("functional", "sequential")) {
  test_that(sprintf("[%s/%s] each step updates the running statistics", backend, kind), {
    d  <- tbn_data()
    tr <- ggml_trainer(tbn_model(kind, backend), batch_size = 16L)
    on.exit(tr$free(), add = TRUE)

    s0 <- tbn_stats(tr$model())
    expect_equal(s0$mean, rep(0, 4)); expect_equal(s0$var, rep(1, 4))

    idx  <- split(seq_len(80L), rep(1:5, each = 16L))
    acts <- lapply(idx, function(i) tbn_acts(kind, tr$model(), d$x[i, , drop = FALSE]))
    for (i in idx) tr$step(d$x[i, , drop = FALSE], d$y[i, , drop = FALSE])

    s   <- tbn_stats(tr$model())
    ref <- ema_ref(acts, 0.2)
    expect_equal(s$mean, ref$mean, tolerance = 1e-4)
    expect_equal(s$var,  ref$var,  tolerance = 1e-4)

    # the same sequence through ag_batch_norm (rows = features)
    bn <- ag_batch_norm(4L, momentum = 0.2)
    ag_train(bn)
    for (a in acts) invisible(bn$forward(ag_tensor(t(a))))
    expect_equal(s$mean, as.numeric(bn$running_mean), tolerance = 1e-4)
    expect_equal(s$var,  as.numeric(bn$running_var),  tolerance = 1e-4)

    # $eval() and $predict() leave them alone
    tr$eval(d$x[1:16, ], d$y[1:16, ])
    invisible(tr$predict(d$x))
    expect_identical(tbn_stats(tr$model()), s)
  })
}

test_that("a partial batch is refused, so every update is over a full batch", {
  d  <- tbn_data()
  tr <- ggml_trainer(tbn_model("functional", "cpu"), batch_size = 16L)
  on.exit(tr$free(), add = TRUE)
  tr$step(d$x[1:16, ], d$y[1:16, ])
  s <- tbn_stats(tr$model())
  expect_error(tr$step(d$x[1:5, ], d$y[1:5, ]), "exactly 16")
  expect_identical(tbn_stats(tr$model()), s)
})

test_that("frozen batch-norm statistics are not updated by the trainer", {
  d <- tbn_data()
  m <- ggml_freeze_bn_stats(tbn_model("sequential", "cpu"))
  tr <- ggml_trainer(m, batch_size = 16L)
  on.exit(tr$free(), add = TRUE)
  for (k in 1:3) tr$step(d$x[1:16, ], d$y[1:16, ])
  s <- tbn_stats(tr$model())
  expect_equal(s$mean, rep(0, 4)); expect_equal(s$var, rep(1, 4))
})

for (backend in tbn_backends()) {
  test_that(sprintf("[%s] conv-shaped input (H != W, C = 3): per-channel update", backend), {
    set.seed(5L)
    n <- 12L; H <- 5L; W <- 7L; C <- 3L
    x <- array(rnorm(n * H * W * C), dim = c(n, H, W, C))
    x <- x + rep(c(2, -1, 4), each = n * H * W)       # distinct channel means
    y <- matrix(rnorm(n * 2L), n, 2L)
    inp <- ggml_input(shape = c(H, W, C))
    out <- inp |> ggml_layer_batch_norm(momentum = 0.5) |> ggml_layer_flatten() |>
      ggml_layer_dense(2L)
    m  <- ggml_compile(ggml_model(inp, out), loss = "mse", backend = backend)
    tr <- ggml_trainer(m, batch_size = 6L)
    on.exit(tr$free(), add = TRUE)
    b1 <- 1:6; b2 <- 7:12
    tr$step(x[b1, , , , drop = FALSE], y[b1, , drop = FALSE])
    tr$step(x[b2, , , , drop = FALSE], y[b2, , drop = FALSE])

    ch <- function(a) matrix(aperm(a, c(1, 2, 3, 4)), ncol = C)   # [n*H*W, C]
    ref <- ema_ref(list(ch(x[b1, , , , drop = FALSE]), ch(x[b2, , , , drop = FALSE])), 0.5)
    s <- tbn_stats(tr$model())
    expect_equal(s$mean, ref$mean, tolerance = 1e-4)
    expect_equal(s$var,  ref$var,  tolerance = 1e-4)
  })
}

test_that("statistics survive $model() -> save/load, and a later fit recalibrates exactly", {
  d  <- tbn_data()
  tr <- ggml_trainer(tbn_model("functional", "cpu"), batch_size = 16L)
  on.exit(tr$free(), add = TRUE)
  for (k in 1:4) tr$step(d$x[1:16 + 16 * (k - 1), ], d$y[1:16 + 16 * (k - 1), ])
  mt <- tr$model()
  s  <- tbn_stats(mt)

  f <- tempfile(fileext = ".rds"); on.exit(unlink(f), add = TRUE)
  ggml_save_model(mt, f)
  ml <- ggml_load_model(f, backend = "cpu")
  wd <- Filter(function(w) !is.null(w$running_mean), ml$node_weights_data)[[1]]
  expect_equal(wd$running_mean, s$mean, tolerance = 1e-6)
  expect_equal(wd$running_var,  s$var,  tolerance = 1e-6)

  # ggml_fit replaces them by the exact statistics of its data -- no EMA on top
  mf <- ggml_fit(mt, d$x, d$y, epochs = 1L, batch_size = 16L, verbose = 0L)
  sf <- tbn_stats(mf)
  expect_equal(sf$mean, colMeans(d$x), tolerance = 1e-4)
  expect_equal(sf$var,  pop_var(d$x),  tolerance = 1e-3)
})

test_that("momentum is validated", {
  x <- ggml_input(shape = 4L)
  expect_error(ggml_layer_batch_norm(x, momentum = 0), "momentum")
  expect_error(ggml_layer_batch_norm(x, momentum = 1.5), "momentum")
  expect_error(ggml_batch_norm(momentum = NA), "momentum")
  expect_identical(ggml_layer_batch_norm(x, momentum = 0.3)$config$momentum, 0.3)
})
