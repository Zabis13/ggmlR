# ggml_callback_cost_tracker(): per-epoch time, per-batch time (mean / max),
# device and process memory, parameter count -- on every loop that runs
# callbacks (C epoch: sequential and single-input functional ggml_fit; R loops:
# multi-input functional ggml_fit and ggml_fit_generator).

ct_free <- function(m) {
  cc <- m$compilation
  if (!is.null(cc$buffer))      ggml_backend_buffer_free(cc$buffer)
  if (!is.null(cc$ctx_weights)) ggml_free(cc$ctx_weights)
  if (!is.null(cc$sched))       ggml_backend_sched_free(cc$sched)
  if (!is.null(cc$backend))     ggml_backend_free(cc$backend)
  if (!is.null(cc$cpu_backend)) ggml_backend_free(cc$cpu_backend)
}

ct_data <- function(n, seed = 3L) {
  set.seed(seed)
  x <- matrix(runif(n * 4L), n, 4L)
  list(x = x, y = matrix(rowSums(x), ncol = 1L))
}

ct_seq <- function(backend = "cpu") {
  set.seed(1L)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(16L, activation = "relu", input_shape = 4L) |>
    ggml_layer_dense(1L)
  ggml_compile(m, optimizer = "adam", loss = "mse", backend = backend)
}

ct_check_history <- function(h, epochs, train_batches, val_batches) {
  expect_identical(nrow(h), as.integer(epochs))
  expect_identical(h$epoch, seq_len(epochs))
  expect_true(all(h$train_batches == train_batches))
  expect_true(all(h$val_batches == val_batches))
  expect_true(all(h$epoch_sec > 0))
  expect_true(all(h$batch_ms_mean > 0))
  expect_true(all(h$batch_ms_max >= h$batch_ms_mean))
  if (val_batches > 0L) {
    expect_true(all(h$val_batch_ms_mean > 0))
    expect_true(all(h$val_batch_ms_max >= h$val_batch_ms_mean))
  } else {
    expect_true(all(is.na(h$val_batch_ms_mean)))
  }
  if (file.exists("/proc/self/status")) expect_true(all(h$rss_peak > 0))
}

test_that("sequential ggml_fit (C epoch): batches, times, params, CPU memory", {
  ggml_set_n_threads(2L)
  d  <- ct_data(128L)
  tr <- ggml_callback_cost_tracker(verbose = FALSE)
  m  <- ct_seq()
  m  <- ggml_fit(m, d$x, d$y, epochs = 3L, batch_size = 16L,
                 validation_split = 0.25, verbose = 0L, callbacks = list(tr))
  ct_check_history(tr$history(), 3L, train_batches = 6L, val_batches = 2L)
  s <- tr$summary()
  expect_identical(s$n_params, 4 * 16 + 16 + 16 * 1 + 1)
  expect_identical(s$epochs, 3L)
  expect_true(s$total_sec > 0)
  expect_true(s$batch_ms_max >= s$batch_ms_mean)
  # CPU backend: no device memory
  expect_true(all(is.na(tr$history()$device_mem_peak)))
  if (file.exists("/proc/self/status")) expect_true(s$rss_hwm >= s$rss_peak)
  ct_free(m)
})

test_that("functional ggml_fit: single input (C epoch) and multi-input (R loop)", {
  ggml_set_n_threads(2L)
  d <- ct_data(128L)

  set.seed(1L)
  inp <- ggml_input(shape = 4L)
  out <- inp |> ggml_layer_dense(8L, activation = "relu") |> ggml_layer_dense(1L)
  m <- ggml_compile(ggml_model(inputs = inp, outputs = out),
                    optimizer = "adam", loss = "mse", backend = "cpu")
  tr <- ggml_callback_cost_tracker(verbose = FALSE)
  m <- ggml_fit(m, d$x, d$y, epochs = 2L, batch_size = 16L,
                validation_split = 0.25, verbose = 0L, callbacks = list(tr))
  ct_check_history(tr$history(), 2L, train_batches = 6L, val_batches = 2L)
  expect_identical(tr$summary()$n_params, 4 * 8 + 8 + 8 + 1)
  ct_free(m)

  set.seed(1L)
  i1 <- ggml_input(shape = 2L); i2 <- ggml_input(shape = 2L)
  h  <- ggml_layer_concatenate(list(i1, i2), axis = 0L) |>
    ggml_layer_dense(8L, activation = "relu") |> ggml_layer_dense(1L)
  m <- ggml_compile(ggml_model(inputs = list(i1, i2), outputs = h),
                    optimizer = "adam", loss = "mse", backend = "cpu")
  tr <- ggml_callback_cost_tracker(verbose = FALSE)
  m <- ggml_fit(m, list(d$x[, 1:2], d$x[, 3:4]), d$y, epochs = 2L,
                batch_size = 16L, validation_split = 0.25, verbose = 0L,
                callbacks = list(tr))
  ct_check_history(tr$history(), 2L, train_batches = 6L, val_batches = 2L)
  expect_identical(tr$summary()$n_params, 4 * 8 + 8 + 8 + 1)
  ct_free(m)
})

test_that("ggml_fit_generator: steps_per_epoch and validation steps", {
  ggml_set_n_threads(2L)
  d <- ct_data(64L)
  gen <- function(rows) {
    i <- 0L
    function() {
      r <- rows[(i %% (length(rows) %/% 16L)) * 16L + seq_len(16L)]
      i <<- i + 1L
      list(x = d$x[r, , drop = FALSE], y = d$y[r, , drop = FALSE])
    }
  }
  tr <- ggml_callback_cost_tracker(verbose = FALSE)
  m <- ct_seq()
  m <- ggml_fit_generator(m, gen(1:48), steps_per_epoch = 3L, epochs = 2L,
                          batch_size = 16L,
                          validation_generator = gen(49:64),
                          validation_steps = 1L, verbose = 0L,
                          callbacks = list(tr))
  ct_check_history(tr$history(), 2L, train_batches = 3L, val_batches = 1L)
  ct_free(m)
})

test_that("statistics reach only callbacks that ask; the tracker resets per fit", {
  ggml_set_n_threads(2L)
  d <- ct_data(64L)
  seen <- list()
  spy <- list(on_epoch_end = function(epoch, logs, state)
    seen[[length(seen) + 1L]] <<- list(state$batch_stats))

  m <- ct_seq()
  m <- ggml_fit(m, d$x, d$y, epochs = 1L, batch_size = 16L, verbose = 0L,
                callbacks = list(spy))
  expect_null(seen[[1L]][[1L]])        # nothing asked, nothing recorded

  tr <- ggml_callback_cost_tracker(verbose = FALSE)
  m <- ggml_fit(m, d$x, d$y, epochs = 2L, batch_size = 16L, verbose = 0L,
                callbacks = list(tr, spy))
  expect_length(seen[[2L]][[1L]]$train_ms, 4L)
  expect_identical(nrow(tr$history()), 2L)
  m <- ggml_fit(m, d$x, d$y, epochs = 1L, batch_size = 16L, verbose = 0L,
                callbacks = list(tr))
  expect_identical(nrow(tr$history()), 1L)   # reset at the start of the fit
  ct_free(m)
})

test_that("early stopping after the tracker still records the last epoch", {
  ggml_set_n_threads(2L)
  d  <- ct_data(64L)
  tr <- ggml_callback_cost_tracker(verbose = FALSE)
  stopper <- list(on_epoch_end = function(epoch, logs, state)
    if (epoch >= 2L) state$stop <- TRUE)
  m <- ct_seq()
  m <- ggml_fit(m, d$x, d$y, epochs = 5L, batch_size = 16L, verbose = 0L,
                callbacks = list(tr, stopper))
  expect_identical(tr$history()$epoch, 1:2)
  expect_identical(tr$summary()$epochs, 2L)
  ct_free(m)
})

test_that("verbose = TRUE prints the summary once, at the end", {
  ggml_set_n_threads(2L)
  d <- ct_data(64L)
  m <- ct_seq()
  expect_message(
    m <- ggml_fit(m, d$x, d$y, epochs = 2L, batch_size = 16L, verbose = 0L,
                  callbacks = list(ggml_callback_cost_tracker())),
    "97 trainable parameters")
  ct_free(m)
})

test_that("Vulkan: device memory peak is sampled", {
  skip_if_not(ggml_vulkan_available(), "Vulkan not available")
  skip_if(ggml_vulkan_device_count() == 0, "No Vulkan devices found")
  ggml_set_n_threads(2L)
  d  <- ct_data(128L)
  tr <- ggml_callback_cost_tracker(verbose = FALSE)
  m  <- ct_seq(backend = "vulkan")
  m  <- ggml_fit(m, d$x, d$y, epochs = 2L, batch_size = 16L, verbose = 0L,
                 callbacks = list(tr))
  h <- tr$history()
  expect_true(all(h$batch_ms_mean > 0))
  mem <- ggml_vulkan_device_memory(0L)
  # NA only on a driver without memory-budget reporting
  if (mem$free < mem$total) {
    expect_true(all(h$device_mem_peak > 0))
    expect_true(all(h$device_mem_peak <= mem$total))
  }
  expect_match(tr$summary()$backend, "Vulkan")
  ct_free(m)
})

test_that("Vulkan: device memory queries are time-sampled, epoch ends always", {
  skip_if_not(ggml_vulkan_available(), "Vulkan not available")
  skip_if(ggml_vulkan_device_count() == 0, "No Vulkan devices found")
  ggml_set_n_threads(2L)
  d <- ct_data(128L)
  counts <- function(interval_ms) {
    old <- options(ggmlR.cost_tracker_mem_interval_ms = interval_ms)
    on.exit(options(old))
    n <- numeric(0)
    spy <- list(on_epoch_end = function(epoch, logs, state)
      n <<- c(n, state$batch_stats$n_mem_queries))
    m <- ct_seq(backend = "vulkan")
    m <- ggml_fit(m, d$x, d$y, epochs = 2L, batch_size = 16L,
                  validation_split = 0.25, verbose = 0L,
                  callbacks = list(ggml_callback_cost_tracker(verbose = FALSE), spy))
    ct_free(m)
    n
  }
  # 6 train + 2 validation batches per epoch
  expect_identical(counts(0), c(8 + 2, 8 + 2))          # every batch + both ends
  expect_identical(counts(1e9), c(2, 2))                # epoch start and end only
})
