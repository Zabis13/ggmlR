# train_precision = "f32" on Vulkan: training drifts less from the CPU than
# "default" does on an fp16 device (RX 9070: f32 matmul with n > 8 runs at f16
# precision unless marked GGML_PREC_F32). Heavy list: not run on CRAN.

tpv_cleanup <- function(model) {
  ggml_backend_sched_free(model$compilation$sched)
  ggml_backend_free(model$compilation$backend)
  if (!is.null(model$compilation$cpu_backend)) {
    ggml_backend_free(model$compilation$cpu_backend)
  }
}

# Fixed seed and size: 64-wide hidden layer, batch 64 (n > 8 reaches the tiles).
tpv_train <- function(backend, prec, steps = 20L) {
  ggml_set_n_threads(2L)
  set.seed(11)
  x <- matrix(rnorm(256 * 32), 256, 32)
  y <- matrix(0, 256, 4)
  y[cbind(1:256, (max.col(x[, 1:4]) - 1L) %% 4L + 1L)] <- 1

  set.seed(1)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(64L, activation = "relu") |>
    ggml_layer_dense(4L, activation = "softmax")
  m$input_shape <- 32L
  m <- ggml_compile(m, optimizer = "adam", loss = "categorical_crossentropy",
                    backend = backend, train_precision = prec)
  tr <- ggml_trainer(m, batch_size = 64L)
  for (i in seq_len(steps)) {
    j <- (i - 1L) %% 4L
    idx <- (j * 64L + 1L):(j * 64L + 64L)
    tr$step(x[idx, , drop = FALSE], y[idx, , drop = FALSE])
  }
  w <- unlist(lapply(ggmlR:::.weight_tensors(tr$model()),
                     ggml_backend_tensor_get_data))
  tr$free(); tpv_cleanup(m)
  w
}

test_that("train_precision = 'f32' brings Vulkan training closer to the CPU", {
  if (!ggml_vulkan_available() || ggml_vulkan_device_count() < 1L)
    skip("Vulkan not available")
  ref   <- tpv_train("cpu", "default")
  w_def <- tpv_train("vulkan", "default")
  w_f32 <- tpv_train("vulkan", "f32")
  rel <- function(w) sqrt(sum((w - ref)^2)) / sqrt(sum(ref^2))
  e_def <- rel(w_def)
  e_f32 <- rel(w_f32)

  expect_true(all(is.finite(w_f32)))
  # f32 tiles: close to the CPU in absolute terms.
  expect_lt(e_f32, 1e-4)
  # Relative claim only where "default" visibly drifts (an fp16 device);
  # on a device without fp16 both paths are f32 and equally close.
  if (e_def > 1e-4) expect_lt(e_f32, 0.1 * e_def)
})
