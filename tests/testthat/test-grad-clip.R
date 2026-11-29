# Gradient clipping by global norm inside ggml-opt (ggml_compile(max_grad_norm =)).
#
# One SGD step over the whole data set (batch = n) changes the weights by
# -lr * g_clipped. With a max_grad_norm far below the gradient's norm, the
# global norm of that change must be lr * max_grad_norm (up to the 1e-6 in
# min(1, max / (norm + 1e-6))). Two copies of one compiled model share their
# init_seed, so a step with a negligible learning rate gives the starting
# weights to diff against (ggml-opt asserts a positive rate).

clip_backends <- function() {
  ok <- tryCatch(isTRUE(ggml_vulkan_available()) && ggml_vulkan_device_count() > 0,
                 error = function(e) FALSE)
  c("cpu", if (ok) "vulkan")
}

clip_weights <- function(m) {
  unlist(lapply(m$layers, function(l)
    lapply(l$weights[c("weight", "bias")], function(t)
      if (is.null(t)) NULL else ggml_backend_tensor_get_data(t))))
}

clip_one_step <- function(m, x, y, lr) {
  cb <- ggmlR:::.ggmlr_tab_lr_callback(lr, "sgd")
  ggml_fit(m, x, y, epochs = 1L, batch_size = nrow(x), verbose = 0L,
           callbacks = list(cb))
}

for (backend in clip_backends()) {
  test_that(sprintf("[%s] one SGD step moves the weights by lr * max_grad_norm", backend), {
    set.seed(8L)
    n <- 64L
    x <- matrix(rnorm(n * 5L, sd = 3), n, 5L)
    y <- matrix(rnorm(n * 2L, sd = 10), n, 2L)     # large targets -> large gradient

    build <- function(max_grad_norm) {
      set.seed(1L)                                   # same init_seed for every copy
      m <- ggml_model_sequential() |>
        ggml_layer_dense(6L, activation = "relu", input_shape = 5L) |>
        ggml_layer_dense(2L)
      ggml_compile(m, optimizer = "sgd", loss = "mse", backend = backend,
                   max_grad_norm = max_grad_norm)
    }
    lr <- 0.1
    # ggml-opt requires a positive rate; 1e-12 moves the weights by ~1e-12,
    # negligible against the lr * max_grad_norm = 1e-3 checked below
    w0 <- clip_weights(clip_one_step(build(NULL), x, y, 1e-12))

    # unclipped step: its size tells us the gradient norm is large
    d_free <- sqrt(sum((clip_weights(clip_one_step(build(NULL), x, y, lr)) - w0)^2))
    max_norm <- 0.01
    expect_gt(d_free, 10 * lr * max_norm)

    d_clip <- sqrt(sum((clip_weights(clip_one_step(build(max_norm), x, y, lr)) - w0)^2))
    expect_equal(d_clip, lr * max_norm, tolerance = 1e-3)

    # a limit above the gradient norm changes nothing
    d_big <- sqrt(sum((clip_weights(clip_one_step(build(1e6), x, y, lr)) - w0)^2))
    expect_equal(d_big, d_free, tolerance = 1e-5)
  })
}

test_that("max_grad_norm is validated and stored", {
  m <- ggml_model_sequential() |> ggml_layer_dense(2L, input_shape = 3L)
  expect_null(ggml_compile(m, backend = "cpu")$compilation$max_grad_norm)
  expect_null(ggml_compile(m, backend = "cpu", max_grad_norm = Inf)$compilation$max_grad_norm)
  expect_identical(ggml_compile(m, backend = "cpu", max_grad_norm = 2)$compilation$max_grad_norm, 2)
  expect_error(ggml_compile(m, backend = "cpu", max_grad_norm = -1), "max_grad_norm")
})

test_that("max_grad_norm survives save/load", {
  set.seed(2L)
  x <- matrix(rnorm(40), 20, 2); y <- matrix(rnorm(20), 20, 1)
  m <- ggml_model_sequential() |> ggml_layer_dense(1L, input_shape = 2L)
  m <- ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu",
                    max_grad_norm = 0.5)
  m <- ggml_fit(m, x, y, epochs = 1L, batch_size = 10L, verbose = 0L)
  f <- tempfile(fileext = ".rds"); on.exit(unlink(f), add = TRUE)
  ggml_save_model(m, f)
  expect_identical(ggml_load_model(f, backend = "cpu")$compilation$max_grad_norm, 0.5)
})
