# MNIST CNN with custom layers that own trainable weights
#
# Checks ggml_layer_custom(weights = ...) on a real model, against the same
# network built from built-in layers:
#
#   baseline: conv 32 -> pool -> flatten -> dense 128 relu -> dense 10 softmax
#   custom:   conv 32 -> channel scale (custom, [1, 1, 32]) -> pool -> flatten
#             -> linear 128 (custom, W [5408, 128] + b) -> PReLU (custom, per unit)
#             -> dense 10 softmax
#
# For each available backend (CPU, Vulkan) it reports time per epoch and test
# accuracy of both networks, then on the custom one:
#   - the learned PReLU slopes and channel scales moved from their init
#   - save / load gives the same predictions
#   - ggml_copy_weights() into a fresh model gives the same predictions
#   - freezing the custom linear layer by name keeps its weights in a fit
#
# Data: dslabs::read_mnist(), as in mnist_cnn.R.
# Env:  MNIST_N_TRAIN (default 60000), MNIST_EPOCHS (default 3)
# Output: printed, and written to /tmp/mnist_custom_layers.txt

library(ggmlR)
if (!requireNamespace("dslabs", quietly = TRUE))
  stop("install.packages(\"dslabs\") to load MNIST")

N_TRAIN <- as.integer(Sys.getenv("MNIST_N_TRAIN", "60000"))
EPOCHS  <- as.integer(Sys.getenv("MNIST_EPOCHS", "3"))
BATCH   <- 128L
OUT     <- "/tmp/mnist_custom_layers.txt"

lines <- character(0)
say <- function(...) { s <- sprintf(...); cat(s, "\n"); lines <<- c(lines, s) }

# ---- data -------------------------------------------------------------------
mnist <- dslabs::read_mnist()
one_hot <- function(y) { m <- matrix(0, length(y), 10L); m[cbind(seq_along(y), y + 1L)] <- 1; m }
idx     <- seq_len(min(N_TRAIN, nrow(mnist$train$images)))
x_train <- array(mnist$train$images[idx, ] / 255, dim = c(length(idx), 28L, 28L, 1L))
y_train <- one_hot(mnist$train$labels[idx])
x_test  <- array(mnist$test$images / 255, dim = c(nrow(mnist$test$images), 28L, 28L, 1L))
y_test  <- mnist$test$labels

# ---- custom layers ------------------------------------------------------------
# Per-channel scale after the convolution (LayerScale-like). The conv output is
# [W, H, C, N] in ggml; a [1, 1, C] weight broadcasts over W, H and the batch.
channel_scale <- ggml_layer_custom(
  name    = "chan_scale",
  weights = list(gamma = function(s) c(1L, 1L, s[3])),   # s = c(H, W, C)
  init    = list(gamma = "ones"),
  forward = function(ctx, x, w) ggml_mul(ctx, x, w$gamma))

# Linear layer: W [fan_in, units] in ggml order, so ggml_mul_mat(W, x) maps
# [fan_in, N] to [units, N]. Default init: glorot for W, zeros for b.
custom_linear <- function(units) ggml_layer_custom(
  name = "linear", output_shape = units,
  weights = list(W = function(s) c(prod(s), units), b = units),
  forward = function(ctx, x, w) ggml_add(ctx, ggml_mul_mat(ctx, w$W, x), w$b))

# PReLU with a learned slope per unit, starting at 0.25.
prelu <- ggml_layer_custom(
  name    = "prelu",
  weights = list(alpha = function(s) s),
  init    = list(alpha = 0.25),
  forward = function(ctx, x, w)
    ggml_sub(ctx, ggml_relu(ctx, x),
             ggml_mul(ctx, ggml_relu(ctx, ggml_neg(ctx, x)), w$alpha)))

# ---- models -------------------------------------------------------------------
build <- function(kind, backend, seed = 1L) {
  fc  <- custom_linear(128L)          # named "fc" where applied: freeze by name
  set.seed(seed)
  inp <- ggml_input(shape = c(28L, 28L, 1L))
  h   <- inp |> ggml_layer_conv_2d(filters = 32L, kernel_size = c(3L, 3L),
                                   activation = "relu", name = "conv")
  out <- if (kind == "baseline") {
    h |> ggml_layer_max_pooling_2d(pool_size = c(2L, 2L)) |>
      ggml_layer_flatten() |>
      ggml_layer_dense(128L, activation = "relu", name = "fc") |>
      ggml_layer_dense(10L, activation = "softmax", name = "out")
  } else {
    h |> channel_scale() |>
      ggml_layer_max_pooling_2d(pool_size = c(2L, 2L)) |>
      ggml_layer_flatten() |>
      fc(name = "fc") |>
      prelu() |>
      ggml_layer_dense(10L, activation = "softmax", name = "out")
  }
  ggml_compile(ggml_model(inputs = inp, outputs = out), optimizer = "adam",
               loss = "categorical_crossentropy", backend = backend)
}

accuracy <- function(model) {
  p <- ggml_predict(model, x_test, batch_size = BATCH)
  mean(max.col(p) - 1L == y_test)
}

weights_of <- function(model, key) {
  hit <- Filter(function(e) !is.null(e[[key]]), model[["node_weights"]])
  ggml_backend_tensor_get_data(hit[[1L]][[key]])
}

n_params <- function(model)
  sum(vapply(model[["node_weights"]], function(e)
    sum(vapply(e, function(t) if (is.null(t)) 0 else as.numeric(ggml_nelements(t)), 0)), 0))

train <- function(kind, backend) {
  m <- build(kind, backend)
  t <- system.time(
    m <- ggml_fit(m, x_train, y_train, epochs = EPOCHS, batch_size = BATCH,
                  verbose = 0L))[["elapsed"]]
  list(model = m, sec_per_epoch = t / EPOCHS, acc = accuracy(m),
       loss = m$history$train_loss)
}

# ---- run ------------------------------------------------------------------------
backends <- "cpu"
if (isTRUE(ggml_vulkan_available()) && ggml_vulkan_device_count() > 0)
  backends <- c(backends, "vulkan")

say("MNIST, custom layers with weights vs built-in layers")
say("train rows %d, epochs %d, batch %d", length(idx), EPOCHS, BATCH)

for (be in backends) {
  say("")
  say("== backend: %s", be)
  base <- train("baseline", be)
  cust <- train("custom", be)
  say("%-9s %10s %10s %12s %10s", "model", "params", "s/epoch", "final loss", "test acc")
  for (r in list(list("baseline", base), list("custom", cust)))
    say("%-9s %10.0f %10.2f %12.4f %10.4f", r[[1]], n_params(r[[2]]$model),
        r[[2]]$sec_per_epoch, tail(r[[2]]$loss, 1), r[[2]]$acc)

  m <- cust$model
  a <- weights_of(m, "alpha"); g <- weights_of(m, "gamma")
  say("PReLU alpha: init 0.25, now mean %.3f, range [%.3f, %.3f]", mean(a), min(a), max(a))
  say("channel gamma: init 1, now mean %.3f, range [%.3f, %.3f]", mean(g), min(g), max(g))

  p_ref <- ggml_predict(m, x_test[1:512, , , , drop = FALSE], batch_size = BATCH)
  tmp <- tempfile(fileext = ".rds")
  ggml_save_model(m, tmp)
  l <- ggml_load_model(tmp, backend = be)
  unlink(tmp)
  say("save/load:        max |diff| = %.2e",
      max(abs(ggml_predict(l, x_test[1:512, , , , drop = FALSE], batch_size = BATCH) - p_ref)))
  cp <- ggml_copy_weights(m, build("custom", be, seed = 99L))
  say("ggml_copy_weights: max |diff| = %.2e",
      max(abs(ggml_predict(cp, x_test[1:512, , , , drop = FALSE], batch_size = BATCH) - p_ref)))

  W1 <- weights_of(m, "W"); o1 <- weights_of(m, "weight")
  fz <- ggml_fit(ggml_freeze_weights(m, layer_names = "fc"),
                 x_train[1:2048, , , , drop = FALSE], y_train[1:2048, ],
                 epochs = 1L, batch_size = BATCH, verbose = 0L)
  say("freeze 'fc':      custom W unchanged = %s, output layer trained = %s",
      identical(weights_of(fz, "W"), W1), !identical(weights_of(fz, "weight"), o1))
}

writeLines(lines, OUT)
cat("\nwritten to", OUT, "\n")
