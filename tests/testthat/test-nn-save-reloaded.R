# Saving a functional model that was loaded but never fitted in this session.
#
# ggml_save_model() used to read the weights only from node_weights -- the live
# tensors ggml_fit()/ggml_trainer() leave behind. A model fresh from
# ggml_load_model() keeps them in node_weights_data instead, so it was written
# WITHOUT weights, and the next load silently initialised new ones. Nothing
# errored; the predictions simply changed.

test_that("a reloaded functional model saves its weights again", {
  set.seed(7L)
  n <- 32L
  x <- matrix(runif(n * 4L), n, 4L)
  y <- matrix(runif(n * 2L), n, 2L)

  inp <- ggml_input(shape = 4L)
  out <- inp |> ggml_layer_dense(6L, activation = "relu") |> ggml_layer_dense(2L)
  m <- ggml_compile(ggml_model(inputs = inp, outputs = out),
                    optimizer = "adam", loss = "mse", backend = "cpu")
  m <- ggml_fit(m, x, y, epochs = 1L, batch_size = 16L, verbose = 0L)
  p0 <- ggml_predict(m, x, batch_size = 16L)

  f1 <- tempfile(fileext = ".rds"); f2 <- tempfile(fileext = ".rds")
  on.exit(unlink(c(f1, f2)), add = TRUE)

  ggml_save_model(m, f1)
  m1 <- ggml_load_model(f1, backend = "cpu")
  ggml_save_model(m1, f2)                      # never fitted: weights as data
  m2 <- ggml_load_model(f2, backend = "cpu")

  expect_false(is.null(readRDS(f2)$node_weights_data))
  expect_equal(ggml_predict(m2, x, batch_size = 16L), p0, tolerance = 1e-6)
})

test_that("weights given as node_weights_data are what gets saved", {
  # The route an exporter takes: build the graph, hand it weights as plain
  # vectors keyed by node id, save -- no fit in between.
  inp <- ggml_input(shape = 3L)
  out <- ggml_layer_dense(inp, 2L, name = "head")
  m <- ggml_compile(ggml_model(inputs = inp, outputs = out),
                    optimizer = "adam", loss = "mse", backend = "cpu")

  W <- matrix(c(1, 2, 3, 4, 5, 6), 2, 3)       # R [out, in]
  b <- c(0.5, -0.5)
  m$node_weights_data <- setNames(
    list(list(weight = as.numeric(t(W)), bias = b)), out$id)

  x <- matrix(c(1, 0, 2, -1, 1, 1), 2, 3, byrow = TRUE)
  ref <- x %*% t(W) + matrix(b, nrow(x), 2L, byrow = TRUE)
  expect_equal(ggml_predict(m, x, batch_size = 2L), ref, tolerance = 1e-6)

  f <- tempfile(fileext = ".rds"); on.exit(unlink(f), add = TRUE)
  ggml_save_model(m, f)
  expect_equal(ggml_predict(ggml_load_model(f, backend = "cpu"), x, batch_size = 2L),
               ref, tolerance = 1e-6)
})

# load -> fit -> predict. The R-vector weights ggml_load_model() attaches win
# over tensors at every graph build, and fit used to leave them in place: the
# model trained (loss fell), but predict() kept returning the weights as loaded,
# bit for bit, while save() wrote the trained ones. All training entry points
# now hand weights over through nn_store_trained_weights(), which drops them.
reload_data <- function() {
  set.seed(11L)
  n <- 64L
  x <- matrix(rnorm(n * 6L), n, 6L)
  y <- matrix(0, n, 2L)
  y[cbind(seq_len(n), ifelse(x[, 1] + x[, 2] > 0, 1L, 2L))] <- 1
  list(x = x, y = y)
}

reload_builders <- list(
  functional = function() {
    inp <- ggml_input(shape = 6L)
    out <- inp |> ggml_layer_dense(16L, activation = "relu") |>
      ggml_layer_dense(2L, activation = "softmax")
    ggml_compile(ggml_model(inp, out), optimizer = "adam",
                 loss = "categorical_crossentropy", backend = "cpu")
  },
  sequential = function() {
    m <- ggml_model_sequential() |>
      ggml_layer_dense(16L, activation = "relu", input_shape = 6L) |>
      ggml_layer_dense(2L, activation = "softmax")
    ggml_compile(m, optimizer = "adam", loss = "categorical_crossentropy",
                 backend = "cpu")
  }
)

for (kind in names(reload_builders)) {
  test_that(paste0(kind, ": predict after load -> fit uses the trained weights"), {
    d <- reload_data()
    m <- ggml_fit(reload_builders[[kind]](), d$x, d$y, epochs = 1L,
                  batch_size = 16L, verbose = 0L)
    f <- tempfile(fileext = ".rds"); on.exit(unlink(f), add = TRUE)
    ggml_save_model(m, f)
    ml <- ggml_load_model(f, backend = "cpu")
    p_loaded <- ggml_predict(ml, d$x, batch_size = 16L)

    ml <- ggml_fit(ml, d$x, d$y, epochs = 20L, batch_size = 16L, verbose = 0L)
    tl <- ml$history$train_loss
    expect_lt(tail(tl, 1L), tl[1L])
    p_after <- ggml_predict(ml, d$x, batch_size = 16L)
    expect_gt(max(abs(p_after - p_loaded)), 1e-3)

    # what predict sees is what save writes
    f2 <- tempfile(fileext = ".rds"); on.exit(unlink(f2), add = TRUE)
    ggml_save_model(ml, f2)
    p_resaved <- ggml_predict(ggml_load_model(f2, backend = "cpu"), d$x,
                              batch_size = 16L)
    expect_equal(p_resaved, p_after, tolerance = 1e-5)
  })

  test_that(paste0(kind, ": ggml_trainer on a loaded model predicts with trained weights"), {
    d <- reload_data()
    m <- ggml_fit(reload_builders[[kind]](), d$x, d$y, epochs = 1L,
                  batch_size = 16L, verbose = 0L)
    f <- tempfile(fileext = ".rds"); on.exit(unlink(f), add = TRUE)
    ggml_save_model(m, f)
    ml <- ggml_load_model(f, backend = "cpu")
    p_loaded <- ggml_predict(ml, d$x, batch_size = 16L)

    tr <- suppressWarnings(ggml_trainer(ml, batch_size = 16L))
    on.exit(tr$free(), add = TRUE)
    for (i in 1:40) tr$step(d$x[1:16, , drop = FALSE], d$y[1:16, , drop = FALSE])
    mt <- tr$model()
    p_tr <- ggml_predict(mt, d$x, batch_size = 16L)
    expect_gt(max(abs(p_tr - p_loaded)), 1e-3)
    expect_equal(p_tr, tr$predict(d$x), tolerance = 1e-5)
  })
}
