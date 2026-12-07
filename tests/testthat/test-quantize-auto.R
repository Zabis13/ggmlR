# ggml_quantize_auto(): post-training type choice against an f32 baseline on
# the same data, absolute tolerance, explicit metric direction, most compressed
# first (or a full search), f32 + message when nothing passes.

qa_free <- function(m) {
  cc <- m$compilation
  if (!is.null(cc$buffer))      ggml_backend_buffer_free(cc$buffer)
  if (!is.null(cc$ctx_weights)) ggml_free(cc$ctx_weights)
  if (!is.null(cc$sched))       ggml_backend_sched_free(cc$sched)
  if (!is.null(cc$backend))     ggml_backend_free(cc$backend)
  if (!is.null(cc$cpu_backend)) ggml_backend_free(cc$cpu_backend)
}

# Input size 32 and a 64-unit hidden layer: both block types apply.
qa_setup <- function(n = 512L, classes = FALSE) {
  set.seed(7L)
  x <- matrix(runif(n * 32L), n, 32L)
  if (classes) {
    cls <- 1L + (rowSums(x[, 1:4]) > 2) + (rowSums(x[, 5:8]) > 2)
    y <- diag(3L)[cls, , drop = FALSE]
  } else {
    y <- matrix(rowSums(x[, 1:4]), ncol = 1L)
  }
  set.seed(1L)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(64L, activation = "relu", input_shape = 32L) |>
    ggml_layer_dense(64L, activation = "relu") |>
    ggml_layer_dense(ncol(y), activation = if (classes) "softmax" else NULL)
  m <- ggml_compile(m, optimizer = "adam",
                    loss = if (classes) "categorical_crossentropy" else "mse",
                    backend = "cpu")
  tr <- seq_len(n * 3L / 4L); va <- setdiff(seq_len(n), tr)
  m <- ggml_fit(m, x[tr, ], y[tr, , drop = FALSE], epochs = 3L,
                batch_size = 32L, verbose = 0L)
  list(model = m, x = x[va, ], y = y[va, , drop = FALSE])
}

test_that("a loose tolerance takes the most compressed type and stops", {
  ggml_set_n_threads(2L)
  s <- qa_setup()
  r <- ggml_quantize_auto(s$model, s$x, s$y, tolerance = 1e6, metric = "mse")
  expect_identical(r$type, "q4_0")
  expect_identical(r$table$type, c("f32", "q4_0"))      # search = "first" stops
  expect_true(all(r$table$passed))
  expect_identical(r$model$compilation$weight_type, "q4_0")
  # the returned model predicts like ggml_quantize_model() of that type
  ref <- ggml_quantize_model(s$model, "q4_0")
  expect_identical(ggml_predict(r$model, s$x), ggml_predict(ref, s$x))
  # baseline = the f32 model on the same data
  p0 <- ggml_predict(ggml_quantize_model(s$model, "f32"), s$x)
  expect_equal(r$baseline, mean((p0 - s$y)^2))
  qa_free(s$model)
})

test_that("search = 'all' evaluates every type; sizes shrink with bits", {
  ggml_set_n_threads(2L)
  s <- qa_setup()
  r <- ggml_quantize_auto(s$model, s$x, s$y, tolerance = 1e6, metric = "loss",
                          types = c("f16", "q8_0", "q4_0"), search = "all")
  expect_identical(r$table$type, c("f32", "q4_0", "q8_0", "f16"))
  expect_identical(r$type, "q4_0")                       # most compressed pass
  sz <- r$table$size_ratio
  expect_identical(sz[1L], 1)
  expect_true(sz[2L] < sz[3L] && sz[3L] < sz[4L] && sz[4L] < 1)
  # keep_output: the 64 -> 1 output layer stays f32 in every candidate
  expect_true(all(r$table$f32_layers[-1L] == 1L))
  expect_equal(r$table$degradation, r$table$metric - r$baseline)
  qa_free(s$model)
})

test_that("nothing passes: f32 model and a message, not an error", {
  ggml_set_n_threads(2L)
  s  <- qa_setup()
  p0 <- ggml_predict(s$model, s$x)
  # Distance from the f32 predictions: 0 for f32, > 0 for any quantized type.
  dist <- function(p, y) max(abs(p - p0))
  expect_message(
    r <- ggml_quantize_auto(s$model, s$x, s$y, tolerance = 0, metric = dist,
                            higher_is_better = FALSE, search = "all"),
    "returning the f32 model")
  expect_identical(r$type, "f32")
  expect_identical(r$model$compilation$weight_type, "f32")
  expect_identical(r$table$passed, c(TRUE, FALSE, FALSE, FALSE))
  expect_identical(ggml_predict(r$model, s$x), p0)
  qa_free(s$model)
})

test_that("accuracy: higher is better, degradation = baseline - value", {
  ggml_set_n_threads(2L)
  s <- qa_setup(classes = TRUE)
  r <- ggml_quantize_auto(s$model, s$x, s$y, tolerance = 1, metric = "accuracy",
                          search = "all")
  expect_equal(r$table$degradation, r$baseline - r$table$metric)
  p0 <- ggml_predict(ggml_quantize_model(s$model, "f32"), s$x)
  expect_equal(r$baseline, mean(max.col(p0, "first") == max.col(s$y, "first")))
  # class labels as a vector give the same metric
  r2 <- ggml_quantize_auto(s$model, s$x, max.col(s$y, "first"), tolerance = 1,
                           metric = "accuracy", types = "q8_0")
  expect_equal(r2$baseline, r$baseline)
  qa_free(s$model)
})

test_that("small validation sets warn", {
  ggml_set_n_threads(2L)
  s <- qa_setup()
  expect_warning(
    ggml_quantize_auto(s$model, s$x[1:50, ], s$y[1:50, , drop = FALSE],
                       tolerance = 1e6, metric = "mse"),
    "only 50 validation rows")
  sc <- qa_setup(classes = TRUE)
  expect_warning(
    ggml_quantize_auto(sc$model, sc$x, sc$y, tolerance = 0.001,
                       metric = "accuracy"),
    "one sample moves accuracy")
  qa_free(s$model); qa_free(sc$model)
})

test_that("argument checks", {
  ggml_set_n_threads(2L)
  s <- qa_setup()
  f <- function(p, y) mean(p)
  expect_error(ggml_quantize_auto(s$model, s$x, s$y, tolerance = 0.1, metric = f),
               "higher_is_better")
  expect_error(ggml_quantize_auto(s$model, s$x, s$y, tolerance = 0.1,
                                  metric = "accuracy", higher_is_better = FALSE),
               "contradicts")
  expect_error(ggml_quantize_auto(s$model, s$x, s$y, tolerance = -1), "tolerance")
  expect_error(ggml_quantize_auto(s$model, s$x, s$y, tolerance = 0.1,
                                  types = "q2_k"), "types")
  expect_error(ggml_quantize_auto(s$model, s$x, s$y, tolerance = 0.1,
                                  metric = "f1"), "unknown metric")
  expect_error(ggml_quantize_auto(s$model, s$x, s$y, tolerance = 0.1,
                                  metric = function(p, y) c(1, 2),
                                  higher_is_better = FALSE), "one number")
  qa_free(s$model)
})

test_that("multi-output: built-in metric refused, function metric on the list", {
  ggml_set_n_threads(2L)
  set.seed(4L)
  n <- 256L
  x <- matrix(runif(n * 32L), n, 32L)
  y <- list(a = matrix(rowSums(x[, 1:4]), ncol = 1L),
            b = matrix(x[, 5] - x[, 6], ncol = 1L))
  inp <- ggml_input(shape = 32L)
  t <- inp |> ggml_layer_dense(64L, activation = "relu", name = "trunk")
  set.seed(1L)
  m <- ggml_compile(
    ggml_model(inputs = inp,
               outputs = list(t |> ggml_layer_dense(1L, name = "a"),
                              t |> ggml_layer_dense(1L, name = "b"))),
    optimizer = "adam", loss = "mse", backend = "cpu")
  m <- ggml_fit(m, x, y, epochs = 2L, batch_size = 32L, verbose = 0L)
  expect_error(ggml_quantize_auto(m, x, y, tolerance = 1, metric = "mse"),
               "single-output")
  both <- function(p, y) mean((p$a - y$a)^2) + mean((p$b - y$b)^2)
  r <- ggml_quantize_auto(m, x, y, tolerance = 1e6, metric = both,
                          higher_is_better = FALSE)
  expect_identical(r$type, "q4_0")
  qa_free(m)
})
