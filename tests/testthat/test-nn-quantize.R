# ggml_quantize_model(): post-training weight types for prediction.
#
# Two kinds of check, kept apart on purpose:
#   - path correctness: ggml_predict() of a quantized model against an R
#     forward pass over the same weights dequantized in R. Tight, the same for
#     every type: it catches implementation bugs (block layout, wrong type).
#   - format quality: rms error and correlation against the f32 prediction.
#     Loose: it describes what 4/8/16-bit weights cost, not the code.
# Thresholds come from runs with these seeds (q4_0 rms/sd ~0.22, q8_0 ~0.012).

q_data <- function(n = 96L, p = 32L, seed = 1L) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  y <- matrix(x %*% rnorm(p) / sqrt(p), ncol = 1L)
  list(x = x, y = y)
}

q_seq <- function(p = 32L, backend = "cpu", seed = 1L) {
  d <- q_data(p = p, seed = seed)
  set.seed(seed)                                   # fixes init_seed of the model
  m <- ggml_model_sequential() |>
    ggml_layer_dense(64L, activation = "relu", input_shape = p) |>
    ggml_layer_dense(64L, activation = "relu") |>
    ggml_layer_dense(1L)
  m <- ggml_compile(m, optimizer = "adam", loss = "mse", backend = backend)
  m <- ggml_fit(m, d$x, d$y, epochs = 3L, batch_size = 32L, verbose = 0L)
  list(model = m, x = d$x)
}

q_fun <- function(backend = "cpu", seed = 1L) {
  d <- q_data(seed = seed)
  set.seed(seed)
  inp <- ggml_input(shape = 32L)
  out <- inp |> ggml_layer_dense(64L, activation = "relu") |>
    ggml_layer_dense(64L, activation = "relu") |> ggml_layer_dense(1L)
  m <- ggml_model(inputs = inp, outputs = out)
  m <- ggml_compile(m, optimizer = "adam", loss = "mse", backend = backend)
  m <- ggml_fit(m, d$x, d$y, epochs = 3L, batch_size = 32L, verbose = 0L)
  list(model = m, x = d$x)
}

q_rms_rel <- function(q, ref) sqrt(mean((q - ref)^2)) / sd(ref)

# R forward pass of the 3-layer sequential MLP above, with the dense weights a
# quantized model actually stores (dequantized in R); f16 compares with f32.
q_manual_predict <- function(model, q, x) {
  h <- x
  n <- length(model$layers)
  for (i in seq_len(n)) {
    l <- model$layers[[i]]
    w <- ggml_backend_tensor_get_data(l$weights$weight)
    e <- q$compilation$quant[[as.character(i)]]
    if (!is.null(e$data))
      w <- if (e$type == GGML_TYPE_Q4_0) dequantize_row_q4_0(e$data, length(w))
           else dequantize_row_q8_0(e$data, length(w))
    b <- ggml_backend_tensor_get_data(l$weights$bias)
    h <- h %*% matrix(w, ncol = l$config$units) + rep(b, each = nrow(h))
    if (i < n) h <- pmax(h, 0)
  }
  h
}

check_path <- function(s) {
  for (t in c("f16", "q8_0", "q4_0")) {
    q <- ggml_quantize_model(s$model, t, keep_output = FALSE)
    expect_lt(max(abs(ggml_predict(q, s$x) - q_manual_predict(s$model, q, s$x))),
              0.02, label = sprintf("%s: ggml vs R dequantized forward", t))
  }
}

check_quality <- function(s) {
  ref <- ggml_predict(s$model, s$x)
  expect_gt(sd(ref), 0.1)                           # the normalisation means something
  pred <- lapply(c(f16 = "f16", q8_0 = "q8_0", q4_0 = "q4_0"), function(t)
    ggml_predict(ggml_quantize_model(s$model, t), s$x))
  err <- vapply(pred, q_rms_rel, 0, ref = ref)
  expect_lt(err[["f16"]], 0.01)
  expect_lt(err[["q8_0"]], 0.03)
  expect_lt(err[["q4_0"]], 0.35)
  expect_gt(cor(pred[["q4_0"]], ref)[1, 1], 0.98)
  expect_gt(err[["q4_0"]], 0)                       # really quantized
  expect_lte(err[["f16"]], err[["q4_0"]])           # types not mixed up
  # back to f32 = exactly the original prediction
  back <- ggml_quantize_model(ggml_quantize_model(s$model, "q4_0"), "f32")
  expect_identical(ggml_predict(back, s$x), ref)
}

test_that("path: quantized predict equals an R forward over dequantized weights", {
  check_path(q_seq())
})

test_that("quality: sequential f16 / q8_0 / q4_0 against f32", {
  check_quality(q_seq())
})

test_that("quality: functional f16 / q8_0 / q4_0 against f32", {
  check_quality(q_fun())
})

test_that("keep_output keeps the output layer f32; types are recorded", {
  s <- q_seq()
  q <- ggml_quantize_model(s$model, "q8_0")
  expect_identical(q$compilation$weight_type, "q8_0")
  expect_identical(unname(q$compilation$quant_types), c("q8_0", "q8_0", "f32"))
  q2 <- ggml_quantize_model(s$model, "q8_0", keep_output = FALSE)
  expect_identical(unname(q2$compilation$quant_types), c("q8_0", "q8_0", "q8_0"))

  f <- q_fun()
  qf <- ggml_quantize_model(f$model, "q4_0")
  expect_identical(sort(unname(qf$compilation$quant_types)), c("f32", "q4_0", "q4_0"))
})

test_that("a layer whose input size is not a multiple of 32 stays f32, with one warning", {
  s <- q_seq(p = 10L)
  expect_warning(q <- ggml_quantize_model(s$model, "q8_0"), "layer 1 \\(input size 10\\)")
  expect_identical(unname(q$compilation$quant_types), c("f32", "q8_0", "f32"))
  expect_silent(ggml_predict(q, s$x))               # predict stays quiet
  # f16 has no block size: every layer converts
  expect_silent(q16 <- ggml_quantize_model(s$model, "f16"))
  expect_identical(unname(q16$compilation$quant_types), c("f16", "f16", "f32"))
})

test_that("a quantized model refuses further training until set back to f32", {
  s <- q_seq()
  d <- q_data()
  q <- ggml_quantize_model(s$model, "q8_0")
  expect_error(ggml_fit(q, d$x, d$y, epochs = 1L, verbose = 0L), "quantized")
  expect_error(ggml_trainer(q), "quantized")
  back <- ggml_quantize_model(q, "f32")
  expect_s3_class(ggml_fit(back, d$x, d$y, epochs = 1L, verbose = 0L),
                  "ggml_sequential_model")
})

test_that("argument checks", {
  s <- q_seq()
  expect_error(ggml_quantize_model(s$model, "q4_k"), "must be one of")
  expect_error(ggml_quantize_model(s$model, "q8_0", keep_output = NA), "keep_output")
  expect_error(ggml_quantize_model(list(), "q8_0"), "sequential or functional")
  m <- ggml_model_sequential() |> ggml_layer_dense(4L, input_shape = 32L)
  expect_error(ggml_quantize_model(m, "q8_0"), "compile")
})

test_that("save/load keeps the weight type; format 3 files load as f32", {
  for (s in list(q_seq(), q_fun())) {
    q   <- ggml_quantize_model(s$model, "q4_0")
    tmp <- tempfile(fileext = ".rds")
    on.exit(unlink(tmp), add = TRUE)
    ggml_save_model(q, tmp)
    l <- ggml_load_model(tmp, backend = "cpu")
    expect_identical(l$compilation$weight_type, "q4_0")
    expect_identical(l$compilation$quant_types, q$compilation$quant_types)
    expect_equal(ggml_predict(l, s$x), ggml_predict(q, s$x), tolerance = 1e-6)

    # a format-3 file (no weight_type) is an unquantized model
    d <- readRDS(tmp)
    d$version <- 3L
    d$compilation$weight_type <- NULL
    d$compilation$keep_output <- NULL
    saveRDS(d, tmp)
    l3 <- ggml_load_model(tmp, backend = "cpu")
    expect_identical(nn_model_weight_type(l3), "f32")
    expect_equal(ggml_predict(l3, s$x), ggml_predict(s$model, s$x), tolerance = 1e-6)
  }
})

test_that("Vulkan: path and quality checks hold on the GPU", {
  skip_if_no_gpu()
  s <- q_seq(backend = "vulkan")
  # f32 tiles for the f32 reference: without the flag a Vulkan f32 matmul runs
  # at f16 precision (see predict_precision)
  s$model$compilation$predict_precision <- "f32"
  check_path(s)
  check_quality(s)
})
