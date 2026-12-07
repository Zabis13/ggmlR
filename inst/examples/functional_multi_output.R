# Multi-Output Model: one input, a shared trunk, two heads
#
# Functional API example with two outputs trained jointly:
#   head "reg": regression,      loss = mse
#   head "cls": 3-class softmax, loss = categorical_crossentropy
#
#   inp -> Dense(32, relu) -> Dense(32, relu) -+-> Dense(1)             "reg"
#                                              +-> Dense(3, softmax)    "cls"
#
# The optimised total is sum(loss_weights[i] * loss_i). Two models with
# strongly different weights show that the weights act: each model ends up
# better on the head it favours.
#
# The last block trains the same model from a generator and checks it against
# ggml_fit() on the same data without shuffling: both feed the same batches in
# the same order, so the predictions must agree.
#
# Self-checking (stopifnot) and dependency-free: synthetic data, fixed seed.
# Not run by R CMD check (lives in inst/examples).

library(ggmlR)

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
set.seed(42)
N <- 512L; N_FEAT <- 6L; N_CLS <- 3L
x <- matrix(runif(N * N_FEAT, -1, 1), N, N_FEAT)
y_reg <- matrix(x[, 1] * 2 - x[, 2] + 0.5 * x[, 3] * x[, 4], ncol = 1L)
cls   <- 1L + (x[, 5] > -0.3) + (x[, 5] + x[, 6] > 0.6)          # 1..3
y_cls <- diag(N_CLS)[cls, , drop = FALSE]                         # one-hot
y     <- list(reg = y_reg, cls = y_cls)

# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
build <- function(loss_weights, seed = 1L) {
  inp   <- ggml_input(shape = N_FEAT, name = "x")
  trunk <- inp |>
    ggml_layer_dense(32L, activation = "relu", name = "trunk1") |>
    ggml_layer_dense(32L, activation = "relu", name = "trunk2")
  reg <- trunk |> ggml_layer_dense(1L, name = "reg")
  cls <- trunk |> ggml_layer_dense(N_CLS, activation = "softmax", name = "cls")
  set.seed(seed)                      # same initial weights for every build
  ggml_compile(ggml_model(inputs = inp, outputs = list(reg, cls)),
               optimizer    = "adam",
               loss         = list(reg = "mse", cls = "categorical_crossentropy"),
               loss_weights = loss_weights)
}

EPOCHS <- 30L; BS <- 32L

# ----------------------------------------------------------------------------
# 1. Loss weights act: favour one head, then the other
# ----------------------------------------------------------------------------
fit_eval <- function(loss_weights) {
  m <- build(loss_weights)
  m <- ggml_fit(m, x, y, epochs = EPOCHS, batch_size = BS,
                shuffle = FALSE, verbose = 0L)
  stopifnot(all(is.finite(unlist(m$history$train_loss))),
            all(is.finite(unlist(m$history$train_reg_loss))),
            all(is.finite(unlist(m$history$train_cls_loss))))
  ev <- ggml_evaluate(m, x, y, batch_size = BS)
  stopifnot(is.finite(ev$loss), is.finite(ev$reg_loss), is.finite(ev$cls_loss))
  list(model = m, eval = ev)
}

r_reg <- fit_eval(c(reg = 1, cls = 0.01))   # regression first
r_cls <- fit_eval(c(reg = 0.01, cls = 1))   # classification first

cat(sprintf("weights reg=1,    cls=0.01: reg mse %.4f  cls ce %.4f\n",
            r_reg$eval$reg_loss, r_reg$eval$cls_loss))
cat(sprintf("weights reg=0.01, cls=1   : reg mse %.4f  cls ce %.4f\n",
            r_cls$eval$reg_loss, r_cls$eval$cls_loss))
stopifnot(r_reg$eval$reg_loss < r_cls$eval$reg_loss,
          r_cls$eval$cls_loss < r_reg$eval$cls_loss)

# Predictions: one matrix per head, named after the output layers
p <- ggml_predict(r_reg$model, x, batch_size = BS)
stopifnot(is.list(p),
          identical(names(p), c("reg", "cls")),
          identical(dim(p$reg), c(N, 1L)),
          identical(dim(p$cls), c(N, N_CLS)),
          all(is.finite(p$reg)), all(is.finite(p$cls)),
          isTRUE(all.equal(rowSums(p$cls), rep(1, N), tolerance = 1e-4)))
cat(sprintf("cls accuracy (reg-weighted model): %.3f\n",
            mean(max.col(p$cls) == cls)))

# ----------------------------------------------------------------------------
# 2. The same training from a generator == ggml_fit(shuffle = FALSE)
# ----------------------------------------------------------------------------
# Deterministic, full batches only (N is a multiple of BS), rows in order.
# steps_per_epoch bounds each epoch; the generator wraps around by itself.
stopifnot(N %% BS == 0L)
make_gen <- function() {
  i <- 0L
  function() {
    r <- i + seq_len(BS)
    i <<- (i + BS) %% N
    list(inputs = list(x[r, , drop = FALSE]),
         labels = list(reg = y_reg[r, , drop = FALSE], cls = y_cls[r, , drop = FALSE]))
  }
}
LW <- c(reg = 1, cls = 0.01)
m_fit <- build(LW)
m_fit <- ggml_fit(m_fit, x, y, epochs = 3L, batch_size = BS,
                  shuffle = FALSE, verbose = 0L)
m_gen <- build(LW)
m_gen <- ggml_fit_generator(m_gen, make_gen(), steps_per_epoch = N %/% BS,
                            epochs = 3L, batch_size = BS, verbose = 0L)

p_fit <- ggml_predict(m_fit, x, batch_size = BS)
p_gen <- ggml_predict(m_gen, x, batch_size = BS)
stopifnot(identical(names(p_gen), names(p_fit)),
          isTRUE(all.equal(p_gen, p_fit, tolerance = 1e-6)),
          isTRUE(all.equal(unlist(m_gen$history$train_loss),
                           unlist(m_fit$history$train_loss), tolerance = 1e-6)))
cat("generator == ggml_fit(shuffle = FALSE): OK\n")
