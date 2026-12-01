# ggml_layer_custom(weights = ...): custom layers that own trainable weights.

cwl_data <- function(n = 64L, p = 8L) {
  set.seed(21)
  x <- matrix(rnorm(n * p), n, p)
  list(x = x, y = matrix(x %*% seq_len(p) / p, ncol = 1L))
}

# A custom linear layer: W is [p, k] in ggml order, so ggml_mul_mat(W, x)
# maps [p, N] to [k, N], i.e. x %*% matrix(W, p, k) + b in R.
cwl_linear <- function(k, W0 = NULL, b0 = NULL, name = NULL, trainable = TRUE) {
  init <- list()
  if (!is.null(W0)) init$W <- W0
  if (!is.null(b0)) init$b <- b0
  ggml_layer_custom(
    name = name, output_shape = k, trainable = trainable,
    weights = list(W = function(s) c(s, k), b = k),
    init = if (length(init)) init,
    forward = function(ctx, x, w) ggml_add(ctx, ggml_mul_mat(ctx, w$W, x), w$b))
}

cwl_prelu <- function() ggml_layer_custom(
  name    = "prelu",
  weights = list(alpha = function(in_shape) in_shape),
  init    = list(alpha = 0.25),
  forward = function(ctx, x, w)
    ggml_sub(ctx, ggml_relu(ctx, x),
             ggml_mul(ctx, ggml_relu(ctx, ggml_neg(ctx, x)), w$alpha)))

cwl_model <- function(layer, p = 8L, seed = 1L) {
  set.seed(seed)
  inp <- ggml_input(shape = p)
  out <- inp |> layer() |> ggml_layer_dense(1L, name = "head")
  ggml_compile(ggml_model(inputs = inp, outputs = out), optimizer = "adam",
               loss = "mse", backend = "cpu")
}

cwl_weight <- function(model, key) {
  nw <- model[["node_weights"]]
  hit <- Filter(function(e) !is.null(e[[key]]), nw)
  ggml_backend_tensor_get_data(hit[[1L]][[key]])
}

test_that("forward gets the weights with their values and shapes", {
  d  <- cwl_data()
  W0 <- seq(-1, 1, length.out = 8L * 3L)
  b0 <- c(0.1, -0.2, 0.3)
  set.seed(1)
  inp <- ggml_input(shape = 8L)
  m <- ggml_compile(ggml_model(inp, inp |> cwl_linear(3L, W0, b0)()),
                    loss = "mse", backend = "cpu")
  ref <- d$x %*% matrix(W0, 8L, 3L) + rep(b0, each = nrow(d$x))
  expect_equal(ggml_predict(m, d$x), ref, tolerance = 1e-5)
})

test_that("custom weights train, and a fresh model predicts the same twice", {
  d <- cwl_data()
  m <- cwl_model(function(x) cwl_prelu()(x))
  expect_identical(ggml_predict(m, d$x), ggml_predict(m, d$x))   # init_seed
  f <- ggml_fit(m, d$x, d$y, epochs = 20L, batch_size = 16L, verbose = 0L)
  tl <- f$history$train_loss
  expect_lt(tl[length(tl)], tl[1])
  a <- cwl_weight(f, "alpha")
  expect_length(a, 8L)
  expect_false(all(a == 0.25))                                  # the slope learned
})

test_that("save / load and ggml_copy_weights keep custom weights", {
  d <- cwl_data()
  f <- ggml_fit(cwl_model(function(x) cwl_linear(4L)(x)), d$x, d$y,
                epochs = 3L, batch_size = 16L, verbose = 0L)
  pf  <- ggml_predict(f, d$x)
  tmp <- tempfile(fileext = ".rds")
  on.exit(unlink(tmp), add = TRUE)
  ggml_save_model(f, tmp)
  l <- ggml_load_model(tmp, backend = "cpu")
  expect_equal(ggml_predict(l, d$x), pf, tolerance = 1e-6)
  l <- ggml_fit(l, d$x, d$y, epochs = 1L, batch_size = 16L, verbose = 0L)  # trains on
  c2 <- ggml_copy_weights(f, cwl_model(function(x) cwl_linear(4L)(x), seed = 9L))
  expect_equal(ggml_predict(c2, d$x), pf, tolerance = 1e-6)
})

test_that("freezing a custom layer by name keeps its weights", {
  d <- cwl_data()
  m <- cwl_model(function(x) cwl_linear(4L)(x, name = "lin"))   # node name
  m <- ggml_fit(m, d$x, d$y, epochs = 1L, batch_size = 16L, verbose = 0L)
  W1 <- cwl_weight(m, "W"); h1 <- cwl_weight(m, "weight")
  m <- ggml_freeze_weights(m, layer_names = "lin")
  m <- ggml_fit(m, d$x, d$y, epochs = 3L, batch_size = 16L, verbose = 0L)
  expect_identical(cwl_weight(m, "W"), W1)
  expect_false(identical(cwl_weight(m, "weight"), h1))           # the head trains
  # trainable = FALSE at construction does the same
  m2 <- cwl_model(function(x) cwl_linear(4L, W0 = 0.1, trainable = FALSE)(x))
  m2 <- ggml_fit(m2, d$x, d$y, epochs = 2L, batch_size = 16L, verbose = 0L)
  expect_lt(max(abs(cwl_weight(m2, "W") - 0.1)), 1e-6)       # 0.1 as f32; training moves it far more
})

test_that("one custom layer applied twice shares its weights; tidy counts them once", {
  d <- cwl_data()
  set.seed(2)
  shared <- cwl_linear(8L)
  inp <- ggml_input(shape = 8L)
  out <- inp |> shared() |> ggml_layer_dense(8L) |> shared() |> ggml_layer_dense(1L)
  m <- ggml_compile(ggml_model(inp, out), loss = "mse", backend = "cpu")
  f <- ggml_fit(m, d$x, d$y, epochs = 2L, batch_size = 16L, verbose = 0L)
  ws <- Filter(function(e) !is.null(e[["W"]]), f[["node_weights"]])
  expect_length(ws, 2L)                                         # one per application
  expect_identical(ggml_backend_tensor_get_data(ws[[1]][["W"]]),
                   ggml_backend_tensor_get_data(ws[[2]][["W"]]))
  skip_if_not_installed("tibble")
  td <- .ggmlr_tidy_functional(m)
  cust <- td$params[td$type == "custom"]
  expect_identical(sort(cust), c(0L, 8L * 8L + 8L))
  expect_identical(sum(td$params), 2L * (8L * 8L + 8L) + 8L + 1L)
})

test_that("bad specifications stop with a clear message", {
  expect_error(ggml_layer_custom(function(ctx, x) x, weights = list(a = 2L)),
               "three arguments")
  expect_error(ggml_layer_custom(function(ctx, x, w) x, weights = list(2L)),
               "unique name")
  expect_error(ggml_layer_custom(function(ctx, x, w) x, weights = list(a = 2L),
                                 init = list(b = 1)), "named by weights")
  expect_error(ggml_layer_custom(function(ctx, x, w) x, weights = list(a = 2L),
                                 init = list(a = "normal")), "glorot_uniform")
  expect_error(ggml_layer_custom(function(ctx, x) x, init = list(a = 1)),
               "no 'weights'")
  d <- cwl_data()
  # a shape that cannot be a tensor, found at build time
  bad <- ggml_layer_custom(function(ctx, x, w) x, name = "bad",
                           weights = list(a = function(s) c(s, 0L)))
  m <- cwl_model(function(x) bad(x))
  expect_error(ggml_predict(m, d$x), "weight 'a' needs 1 to 4 positive sizes")
  # init of the wrong length
  wrong <- ggml_layer_custom(function(ctx, x, w) x, name = "wrong",
                             weights = list(a = 8L), init = list(a = c(1, 2)))
  expect_error(ggml_predict(cwl_model(function(x) wrong(x)), d$x),
               "gave 2 value\\(s\\), the weight has 8")
  # a shared layer meeting a different input size
  sh  <- cwl_prelu()
  inp <- ggml_input(shape = 8L)
  out <- inp |> sh() |> ggml_layer_dense(4L) |> sh()
  m <- ggml_compile(ggml_model(inp, out), loss = "mse", backend = "cpu")
  expect_error(ggml_predict(m, d$x), "is shared")
})
