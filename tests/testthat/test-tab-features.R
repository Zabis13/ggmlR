# The internal "tab_features" node (stage 2 of the parsnip / mlr3 extension):
# one float32 input holding numeric columns and factor level codes, factor
# embeddings looked up with get_rows after a F32 -> I32 cast, concatenated
# with the numeric block.

tf_backends <- function() {
  ok <- tryCatch(isTRUE(ggml_vulkan_available()) && ggml_vulkan_device_count() > 0,
                 error = function(e) FALSE)
  c("cpu", if (ok) "vulkan")
}

tf_data <- function(n = 400L, L = 30L) {
  set.seed(12L)
  effect <- seq(-3, 3, length.out = L)[sample.int(L)]
  code   <- sample.int(L, n, replace = TRUE)          # 1..L, never 0
  x1     <- rnorm(n)
  y      <- effect[code] + 0.5 * x1 + rnorm(n, sd = 0.05)
  list(x = cbind(x1 = x1, f = code), y = matrix(y, ncol = 1L), L = L)
}

tf_model <- function(L, backend) {
  inp <- ggml_input(shape = 2L)
  tf  <- ggmlR:::.ggmlr_tab_features(inp, n_num = 1L, cards = L + 1L, dims = 4L)
  out <- tf |> ggml_layer_dense(16L, activation = "relu") |> ggml_layer_dense(1L)
  list(model = ggml_compile(ggml_model(inp, out), optimizer = "adam", loss = "mse",
                            backend = backend),
       node = tf)
}

for (backend in tf_backends()) {
  test_that(sprintf("[%s] a factor effect is learned through its embedding", backend), {
    d  <- tf_data()
    mm <- tf_model(d$L, backend)
    set.seed(1L)
    m  <- ggml_fit(mm$model, d$x, d$y, epochs = 80L, batch_size = 32L, verbose = 0L,
                   callbacks = list(ggmlR:::.ggmlr_tab_lr_callback(0.01)))
    p  <- ggml_predict(m, d$x, batch_size = 32L)
    expect_lt(mean((p - d$y)^2), 0.1 * var(as.numeric(d$y)))

    # the table was trained, and its row 0 (unknown level: no code 0 in the
    # data, so no gradient) is still exactly zero
    tab <- ggml_backend_tensor_get_data(m[["node_weights"]][[mm$node$id]]$emb_1)
    expect_length(tab, 4L * (d$L + 1L))
    expect_identical(tab[1:4], rep(0, 4))
    expect_gt(max(abs(tab[-(1:4)])), 0.1)            # moved well past the init range

    # the numeric column passes through: same level, different x1 -> different output
    q <- ggml_predict(m, rbind(c(-2, 5), c(2, 5)), batch_size = 2L)
    expect_gt(abs(q[2] - q[1]), 0.5)
    # the unknown level (code 0) is accepted
    expect_true(all(is.finite(ggml_predict(m, rbind(c(0, 0)), batch_size = 1L))))
  })
}

test_that("tab_features weights survive save/load", {
  d  <- tf_data(n = 120L, L = 8L)
  mm <- tf_model(d$L, "cpu")
  m  <- ggml_fit(mm$model, d$x, d$y, epochs = 3L, batch_size = 30L, verbose = 0L)
  p  <- ggml_predict(m, d$x, batch_size = 30L)
  f  <- tempfile(fileext = ".rds"); on.exit(unlink(f), add = TRUE)
  ggml_save_model(m, f)
  expect_equal(ggml_predict(ggml_load_model(f, backend = "cpu"), d$x, batch_size = 30L),
               p, tolerance = 1e-6)
})

test_that("several factors and no numeric columns", {
  set.seed(3L)
  n <- 200L
  x <- cbind(f1 = sample.int(5L, n, TRUE), f2 = sample.int(7L, n, TRUE))
  y <- matrix(c(-1, 0, 1, 2, 3)[x[, 1]] - c(1:7)[x[, 2]] / 7, ncol = 1L)
  inp <- ggml_input(shape = 2L)
  tf  <- ggmlR:::.ggmlr_tab_features(inp, n_num = 0L, cards = c(6L, 8L), dims = c(3L, 2L))
  m   <- ggml_compile(ggml_model(inp, tf |> ggml_layer_dense(1L)), optimizer = "adam",
                      loss = "mse", backend = "cpu")
  expect_identical(ggmlR:::nn_functional_output_shape(tf, list(2L)), 5L)
  m <- ggml_fit(m, x, y, epochs = 60L, batch_size = 25L, verbose = 0L,
                callbacks = list(ggmlR:::.ggmlr_tab_lr_callback(0.02)))
  p <- ggml_predict(m, x, batch_size = 25L)
  expect_lt(mean((p - y)^2), 0.1 * var(as.numeric(y)))
})
