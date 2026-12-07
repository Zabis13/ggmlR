# Stochastic dropout: masks redrawn per training batch (C callback inside
# ggml_opt_epoch, nn_dropout_fill in the R-side loops), identity for
# validation / $eval(), and a real mask for sequential models.

dpb_cleanup <- function(model) {
  ggml_backend_sched_free(model$compilation$sched)
  ggml_backend_free(model$compilation$backend)
  if (!is.null(model$compilation$cpu_backend)) {
    ggml_backend_free(model$compilation$cpu_backend)
  }
}

dpb_model <- function(stochastic = TRUE, rate = 0.5, loss = "mse", seed = 1L) {
  set.seed(seed)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(32L, activation = "relu") |>
    ggml_layer_dropout(rate, stochastic = stochastic) |>
    ggml_layer_dense(2L)
  m$input_shape <- 4L
  ggml_compile(m, optimizer = "adam", loss = loss, backend = "cpu")
}

dpb_data <- function(n, seed = 2L) {
  set.seed(seed)
  x <- matrix(runif(n * 4), n, 4)
  y <- cbind(rowSums(x), x[, 1] - x[, 2])
  list(x = x, y = y)
}

test_that("a sequential stochastic dropout gets a mask, only for training", {
  m <- dpb_model()
  gi <- ggmlR:::nn_build_graph(m, 16L, training = TRUE)
  expect_length(gi$dropout_masks, 1L)
  expect_identical(gi$dropout_masks[[1]]$ne, 32 * 16)
  # Starts as the identity: 1 - rate.
  expect_true(all(ggml_backend_tensor_get_data(gi$dropout_masks[[1]]$mask) == 0.5))
  ggml_free(gi$ctx_compute)

  gi <- ggmlR:::nn_build_graph(m, 16L, training = FALSE)
  expect_length(gi$dropout_masks, 0L)
  ggml_free(gi$ctx_compute)
  dpb_cleanup(m)

  m <- dpb_model(stochastic = FALSE)
  gi <- ggmlR:::nn_build_graph(m, 16L, training = TRUE)
  expect_length(gi$dropout_masks, 0L)
  ggml_free(gi$ctx_compute)
  dpb_cleanup(m)
})

test_that("nn_dropout_fill: Bernoulli(1 - rate), identity, set.seed", {
  m <- dpb_model(rate = 0.25)
  gi <- ggmlR:::nn_build_graph(m, 64L, training = TRUE)
  dm <- gi$dropout_masks
  get <- function() ggml_backend_tensor_get_data(dm[[1]]$mask)

  set.seed(10); ggmlR:::nn_dropout_fill(dm, train = TRUE); a <- get()
  expect_true(all(a %in% c(0, 1)))
  expect_equal(mean(a), 0.75, tolerance = 0.05)       # 2048 values
  b_state <- .Random.seed
  ggmlR:::nn_dropout_fill(dm, train = TRUE); b <- get()
  expect_false(identical(a, b))                       # fresh per call
  set.seed(10); ggmlR:::nn_dropout_fill(dm, train = TRUE)
  expect_identical(get(), a)                          # reproducible

  st <- .Random.seed
  ggmlR:::nn_dropout_fill(dm, train = FALSE)
  expect_true(all(abs(get() - 0.75) < 1e-7))          # identity mask
  expect_identical(.Random.seed, st)                  # eval leaves the RNG alone
  ggml_free(gi$ctx_compute)
  dpb_cleanup(m)
})

test_that("ggml_opt_epoch redraws the mask per training batch, identity for eval", {
  ggml_set_n_threads(2L)
  m <- dpb_model()
  gi <- ggmlR:::nn_build_graph(m, 16L, training = TRUE)
  mask <- gi$dropout_masks[[1]]$mask
  ctx <- ggml_opt_init_for_fit(m$compilation$sched, ggml_opt_loss_type_mse(),
                               ggml_opt_optimizer_type_adamw(), 1L,
                               gi$ctx_compute, gi$inputs, gi$outputs)
  d <- dpb_data(96L)
  ds <- ggml_opt_dataset_init(GGML_TYPE_F32, GGML_TYPE_F32, 4, 2, 96, 1)
  ggml_backend_tensor_set_data(ggml_opt_dataset_data(ds), as.numeric(t(d$x)))
  ggml_backend_tensor_set_data(ggml_opt_dataset_labels(ds), as.numeric(t(d$y)))
  rt <- ggml_opt_result_init(); re <- ggml_opt_result_init()

  seen_train <- list(); seen_eval <- list()
  cb_t <- function(train, ibatch, ibatch_max, t, result)
    seen_train[[length(seen_train) + 1L]] <<- ggml_backend_tensor_get_data(mask)
  cb_e <- function(train, ibatch, ibatch_max, t, result)
    seen_eval[[length(seen_eval) + 1L]] <<- ggml_backend_tensor_get_data(mask)

  set.seed(5)
  ggml_opt_epoch(ctx$opt_ctx, ds, rt, re, idata_split = 64,
                 callback_train = cb_t, callback_eval = cb_e,
                 dropout_masks = gi$dropout_masks)

  # 4 training batches: after batches 1-3 the next batch's mask is drawn ...
  expect_length(seen_train, 4L)
  for (k in 1:3) expect_true(all(seen_train[[k]] %in% c(0, 1)))
  expect_false(identical(seen_train[[1]], seen_train[[2]]))
  expect_false(identical(seen_train[[2]], seen_train[[3]]))
  # ... after the last one the identity is set for the validation part.
  expect_true(all(seen_train[[4]] == 0.5))
  expect_length(seen_eval, 2L)
  for (s in seen_eval) expect_true(all(s == 0.5))

  ggml_opt_result_free(rt); ggml_opt_result_free(re)
  ggml_opt_dataset_free(ds)
  ggml_opt_free(ctx$opt_ctx)
  ggml_free(gi$ctx_compute)
  dpb_cleanup(m)
})

test_that("trainer $eval() runs with dropout off (matches the inference graph)", {
  ggml_set_n_threads(2L)
  m <- dpb_model()
  d <- dpb_data(16L)
  tr <- ggml_trainer(m, batch_size = 16L)
  for (i in 1:3) tr$step(d$x, d$y)
  l_eval <- tr$eval(d$x, d$y)
  p <- tr$predict(d$x)
  # ggml's MSE: mean over the batch and the outputs.
  expect_equal(l_eval, mean((p - d$y)^2), tolerance = 1e-5)
  expect_identical(tr$eval(d$x, d$y), l_eval)          # no stale random mask
  tr$free()
  dpb_cleanup(m)
})

test_that("sequential ggml_fit: stochastic dropout acts, set.seed reproduces", {
  ggml_set_n_threads(2L)
  d <- dpb_data(64L)
  fit_w <- function(stochastic, seed) {
    m <- dpb_model(stochastic = stochastic)
    set.seed(seed)
    m <- ggml_fit(m, d$x, d$y, epochs = 2L, batch_size = 16L,
                  validation_split = 0.25, verbose = 0L)
    w <- lapply(ggmlR:::.weight_tensors(m), ggml_backend_tensor_get_data)
    dpb_cleanup(m)
    w
  }
  w1 <- fit_w(TRUE, 7L)
  expect_identical(fit_w(TRUE, 7L), w1)
  expect_false(identical(fit_w(TRUE, 8L), w1))
  expect_false(identical(fit_w(FALSE, 7L), w1))
})

test_that("functional ggml_fit with stochastic dropout and validation", {
  ggml_set_n_threads(2L)
  d <- dpb_data(64L)
  run <- function(seed) {
    set.seed(1)
    inp <- ggml_input(shape = 4L)
    out <- inp |> ggml_layer_dense(16L, activation = "relu") |>
      ggml_layer_dropout(0.5, stochastic = TRUE) |>
      ggml_layer_dense(2L)
    m <- ggml_model(inputs = inp, outputs = out)
    m <- ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
    set.seed(seed)
    m <- ggml_fit(m, d$x, d$y, epochs = 2L, batch_size = 16L,
                  validation_split = 0.25, verbose = 0L)
    h <- list(train = unlist(m$history$train_loss),
              val   = unlist(m$history$val_loss))
    dpb_cleanup(m)
    h
  }
  h1 <- run(3L)
  expect_true(all(is.finite(c(h1$train, h1$val))))
  expect_identical(run(3L), h1)
  expect_false(identical(run(4L)$train, h1$train))
})

test_that("functional stochastic dropout after conv_2d (4D input) trains", {
  # The [ne, batch] mask must be laid over the 4D [W, H, C, N] conv output;
  # a 2D mask does not broadcast against it in ggml_mul.
  ggml_set_n_threads(2L)
  set.seed(5)
  n <- 32L
  x <- array(runif(n * 6L * 6L * 2L), dim = c(n, 6L, 6L, 2L))
  y <- matrix(0.0, nrow = n, ncol = 2L)
  for (i in seq_len(n)) y[i, (i %% 2L) + 1L] <- 1.0
  run <- function(seed) {
    set.seed(1)
    inp <- ggml_input(shape = c(6L, 6L, 2L))
    out <- inp |>
      ggml_layer_conv_2d(4L, kernel_size = c(3L, 3L), activation = "relu") |>
      ggml_layer_dropout(0.5, stochastic = TRUE) |>
      ggml_layer_flatten() |>
      ggml_layer_dense(2L, activation = "softmax")
    m <- ggml_model(inputs = inp, outputs = out)
    m <- ggml_compile(m, optimizer = "adam",
                      loss = "categorical_crossentropy", backend = "cpu")
    set.seed(seed)
    m <- ggml_fit(m, x, y, epochs = 2L, batch_size = 16L,
                  validation_split = 0.25, verbose = 0L)
    h <- list(train = unlist(m$history$train_loss),
              val   = unlist(m$history$val_loss))
    dpb_cleanup(m)
    h
  }
  h1 <- run(3L)
  expect_true(all(is.finite(c(h1$train, h1$val))))
  expect_identical(run(3L), h1)
  expect_false(identical(run(4L)$train, h1$train))
})
