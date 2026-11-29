# class_weight / sample_weight in ggml_fit(): one set of rules
# (nn_resolve_sample_weights) shared by sequential and functional models.
#
#   * cross-entropy: labels scaled by the weight, zero-weight rows dropped
#   * mean_squared_error: weighted-MSE loss node
#   * any other loss: error
#
# Equalities below compare two fits that start from the same initial weights:
# one uncompiled model compiled twice shares its init_seed.

cleanup_model <- function(model) {
  ggml_backend_sched_free(model$compilation$sched)
  ggml_backend_free(model$compilation$backend)
  if (!is.null(model$compilation$cpu_backend)) {
    ggml_backend_free(model$compilation$cpu_backend)
  }
}

fw_data <- function(n = 64L) {
  set.seed(11L)
  x <- matrix(runif(n * 4L), nrow = n)
  y <- matrix(0, nrow = n, ncol = 2L)
  y[cbind(seq_len(n), ifelse(rowSums(x) > 2, 1L, 2L))] <- 1
  list(x = x, y = y)
}

fw_seq <- function(loss = "categorical_crossentropy") {
  set.seed(3L)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(8L, activation = "relu", input_shape = 4L) |>
    ggml_layer_dense(2L, activation = if (loss == "mse") NULL else "softmax")
  function() ggml_compile(m, optimizer = "adam", loss = loss, backend = "cpu")
}

fw_fun <- function(loss = "categorical_crossentropy", dropout = FALSE) {
  set.seed(3L)
  inp <- ggml_input(shape = 4L)
  h   <- inp |> ggml_layer_dense(8L, activation = "relu")
  if (dropout) h <- h |> ggml_layer_dropout(0.3, stochastic = TRUE)
  out <- h |> ggml_layer_dense(2L, activation = if (loss == "mse") NULL else "softmax")
  m <- ggml_model(inputs = inp, outputs = out)
  function() ggml_compile(m, optimizer = "adam", loss = loss, backend = "cpu")
}

fit_pred <- function(make, x, y, ...) {
  m <- make()
  m <- ggml_fit(m, x, y, epochs = 2L, batch_size = 16L, shuffle = FALSE,
                verbose = 0L, ...)
  p <- ggml_predict(m, x, batch_size = 16L)
  h <- m$history$train_loss
  cleanup_model(m)
  list(pred = p, loss = h)
}

# ============================================================================
# Sequential: regression guard -- same behaviour as before the refactor
# ============================================================================

test_that("sequential: class_weight equals pre-scaled labels (CE)", {
  d <- fw_data(); make <- fw_seq()
  w <- c(1, 3)[max.col(d$y)]
  a <- fit_pred(make, d$x, d$y, class_weight = c("0" = 1, "1" = 3))
  b <- fit_pred(make, d$x, d$y * w)
  expect_equal(a$pred, b$pred, tolerance = 1e-6)
  expect_equal(a$loss, b$loss, tolerance = 1e-6)
})

test_that("sequential: vector sample_weight equals pre-scaled labels (CE)", {
  d <- fw_data(); make <- fw_seq()
  w <- seq(0.5, 2, length.out = nrow(d$y))
  a <- fit_pred(make, d$x, d$y, sample_weight = w)
  b <- fit_pred(make, d$x, d$y * w)
  expect_equal(a$pred, b$pred, tolerance = 1e-6)
})

test_that("sequential: all-ones sample_weight with MSE equals plain MSE", {
  d <- fw_data(); make <- fw_seq("mse")
  a <- fit_pred(make, d$x, d$y, sample_weight = rep(1, nrow(d$y)))
  b <- fit_pred(make, d$x, d$y)
  expect_equal(a$pred, b$pred, tolerance = 1e-5)
})

# ============================================================================
# Sequential: new rules
# ============================================================================

test_that("sequential: zero-weight rows are dropped (CE)", {
  d <- fw_data(); make <- fw_seq()
  w <- rep(1, nrow(d$y)); w[c(3, 20, 41, 60)] <- 0
  keep <- which(w > 0)
  # 60 rows remain; batch 16 keeps 48 of them in both fits
  a <- fit_pred(make, d$x, d$y, sample_weight = w)
  m <- make()
  m <- ggml_fit(m, d$x[keep, ], d$y[keep, ], epochs = 2L, batch_size = 16L,
                shuffle = FALSE, verbose = 0L)
  pb <- ggml_predict(m, d$x, batch_size = 16L)
  cleanup_model(m)
  expect_equal(a$pred, pb, tolerance = 1e-6)
})

test_that("sequential: class_weight with MSE goes through the weighted loss", {
  d <- fw_data(); make <- fw_seq("mse")
  w <- c(1, 3)[max.col(d$y)]
  a <- fit_pred(make, d$x, d$y, class_weight = c("0" = 1, "1" = 3))
  b <- fit_pred(make, d$x, d$y, sample_weight = w)
  expect_equal(a$pred, b$pred, tolerance = 1e-6)
})

test_that("sequential: weights with a loss that is not linear in the labels error", {
  d <- fw_data()
  for (loss in c("mae", "huber", "binary_crossentropy")) {
    m <- fw_seq(loss)()
    expect_error(ggml_fit(m, d$x, d$y, epochs = 1L, batch_size = 16L, verbose = 0L,
                          sample_weight = rep(1, nrow(d$y))),
                 "not linear", info = loss)
    expect_error(ggml_fit(m, d$x, d$y, epochs = 1L, batch_size = 16L, verbose = 0L,
                          class_weight = c("0" = 1, "1" = 2)),
                 "not linear", info = loss)
    cleanup_model(m)
  }
})

test_that("sequential: negative or all-zero weights error", {
  d <- fw_data(); m <- fw_seq()()
  expect_error(ggml_fit(m, d$x, d$y, epochs = 1L, verbose = 0L,
                        sample_weight = c(-1, rep(1, nrow(d$y) - 1L))),
               "non-negative")
  expect_error(ggml_fit(m, d$x, d$y, epochs = 1L, verbose = 0L,
                        sample_weight = rep(0, nrow(d$y))),
               "All weights are zero")
  cleanup_model(m)
})

# ============================================================================
# Functional: the same rules
# ============================================================================

test_that("functional: class_weight equals pre-scaled labels (CE)", {
  d <- fw_data(); make <- fw_fun()
  w <- c(1, 3)[max.col(d$y)]
  a <- fit_pred(make, d$x, d$y, class_weight = c("0" = 1, "1" = 3))
  b <- fit_pred(make, d$x, d$y * w)
  expect_equal(a$pred, b$pred, tolerance = 1e-6)
  expect_equal(a$loss, b$loss, tolerance = 1e-6)
})

test_that("functional: zero-weight rows are dropped (CE)", {
  d <- fw_data(); make <- fw_fun()
  w <- rep(1, nrow(d$y)); w[c(3, 20, 41, 60)] <- 0
  keep <- which(w > 0)
  a <- fit_pred(make, d$x, d$y, sample_weight = w)
  m <- make()
  m <- ggml_fit(m, d$x[keep, ], d$y[keep, ], epochs = 2L, batch_size = 16L,
                shuffle = FALSE, verbose = 0L)
  pb <- ggml_predict(m, d$x, batch_size = 16L)
  cleanup_model(m)
  expect_equal(a$pred, pb, tolerance = 1e-6)
})

test_that("functional: MSE weights reach the weighted loss node", {
  d <- fw_data(); make <- fw_fun("mse")
  a <- fit_pred(make, d$x, d$y, sample_weight = rep(1, nrow(d$y)))
  b <- fit_pred(make, d$x, d$y)
  expect_equal(a$pred, b$pred, tolerance = 1e-5)
  # all-zero mask: the numerator is empty, so the loss is exactly 0
  z <- fit_pred(make, d$x, d$y, sample_weight = matrix(0, nrow(d$y), 2L))
  expect_true(all(z$loss == 0))
})

test_that("functional: weights work in the stochastic-dropout loop", {
  d <- fw_data(); make <- fw_fun(dropout = TRUE)
  expect_no_error(fit_pred(make, d$x, d$y, class_weight = c("0" = 1, "1" = 3)))
  make_mse <- fw_fun("mse", dropout = TRUE)
  z <- fit_pred(make_mse, d$x, d$y, sample_weight = rep(0, nrow(d$y)))
  expect_true(all(z$loss == 0))
})

test_that("functional: same errors as sequential", {
  d <- fw_data()
  m <- fw_fun("mae")()
  expect_error(ggml_fit(m, d$x, d$y, epochs = 1L, verbose = 0L,
                        sample_weight = rep(1, nrow(d$y))), "not linear")
  cleanup_model(m)
})

test_that("functional: several trained outputs with weights error", {
  d <- fw_data()
  set.seed(4L)
  inp   <- ggml_input(shape = 4L)
  trunk <- inp |> ggml_layer_dense(8L, activation = "relu")
  outa  <- ggml_apply(trunk, ggml_dense(2L, name = "head_a"))
  outb  <- ggml_apply(trunk, ggml_dense(1L, name = "head_b"))
  m <- ggml_compile(ggml_model(inputs = inp, outputs = list(outa, outb)),
                    loss = "mse", backend = "cpu")
  expect_error(ggml_fit(m, d$x, list(head_a = d$y, head_b = matrix(rowSums(d$x))),
                        epochs = 1L, verbose = 0L,
                        sample_weight = rep(1, nrow(d$y))),
               "several trained outputs")
  cleanup_model(m)
})

test_that("functional multi-input: CE weights train, weighted MSE errors", {
  d <- fw_data()
  mk <- function(loss) {
    set.seed(5L)
    i1  <- ggml_input(shape = 2L)
    i2  <- ggml_input(shape = 2L)
    h   <- ggml_layer_concatenate(list(i1, i2)) |>
      ggml_layer_dense(8L, activation = "relu")
    out <- h |> ggml_layer_dense(2L, activation = if (loss == "mse") NULL else "softmax")
    ggml_compile(ggml_model(inputs = list(i1, i2), outputs = out),
                 loss = loss, backend = "cpu")
  }
  xs <- list(d$x[, 1:2], d$x[, 3:4])

  m <- mk("categorical_crossentropy")
  expect_no_error(m <- ggml_fit(m, xs, d$y, epochs = 1L, batch_size = 16L,
                                verbose = 0L, class_weight = c("0" = 1, "1" = 3)))
  cleanup_model(m)

  m <- mk("mse")
  expect_error(ggml_fit(m, xs, d$y, epochs = 1L, batch_size = 16L, verbose = 0L,
                        sample_weight = rep(1, nrow(d$y))),
               "multi-input")
  cleanup_model(m)
})
