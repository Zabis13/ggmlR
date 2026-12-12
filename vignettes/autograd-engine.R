## ----setup, include=FALSE-----------------------------------------------------
# Vignette code is executed locally (NOT_CRAN=true) but not on CRAN, where
# the CPU fallback would multi-thread and trip the "CPU time > elapsed" NOTE.
knitr::opts_chunk$set(eval = identical(Sys.getenv("NOT_CRAN"), "true"))

## -----------------------------------------------------------------------------
library(ggmlR)
# ag_device()/ag_dtype() are package-level state; start from a known one
# rather than whatever ran before in the same session.
ag_device("cpu")
ag_dtype("f32")

## -----------------------------------------------------------------------------
# ag_tensor — non-trainable input (e.g. data)
x <- ag_tensor(matrix(1:6 / 6, nrow = 2L))   # [2, 3]

# ag_param — trainable parameter (gradient accumulated)
W <- ag_param(matrix(rnorm(4), nrow = 2L))    # [2, 2]
b <- ag_param(matrix(0.0, 2L, 1L))

## -----------------------------------------------------------------------------
with_grad_tape({
  h    <- ag_relu(ag_add(ag_matmul(W, x), b))   # [2, 3]
  loss <- ag_mean(ag_mul(h, h))                  # scalar MSE-like
})

grads <- backward(loss)

cat("dL/dW:\n"); print(W$grad)
cat("dL/db:\n"); print(b$grad)

## -----------------------------------------------------------------------------
data(iris)
set.seed(42)

x_all <- t(scale(as.matrix(iris[, 1:4])))        # [4, 150]
y_oh  <- model.matrix(~ Species - 1, iris)
y_all <- t(y_oh)                                  # [3, 150]

idx  <- sample(150L)
x_tr <- x_all[, idx[1:120]];  x_vl <- x_all[, idx[121:150]]
y_tr <- y_all[, idx[1:120]];  y_vl <- y_all[, idx[121:150]]

model <- ag_sequential(
  ag_linear(4L,  64L, activation = "relu"),
  ag_batch_norm(64L),
  ag_dropout(0.3),
  ag_linear(64L, 32L, activation = "relu"),
  ag_linear(32L,  3L)
)

params <- model$parameters()
cat("Parameter tensors:", length(params), "\n")

## -----------------------------------------------------------------------------
model_ln <- ag_sequential(
  ag_linear(4L,  64L, activation = "relu"),
  ag_layer_norm(64L),
  ag_linear(64L, 32L, activation = "relu"),
  ag_linear(32L,  3L)
)
cat("LayerNorm model parameters:", length(model_ln$parameters()), "\n")

## -----------------------------------------------------------------------------
set.seed(2)
d_model <- 16L; seq_len <- 8L; n_heads <- 4L

q <- ag_param(matrix(runif(d_model * seq_len, -1, 1), d_model, seq_len))
k <- ag_param(matrix(runif(d_model * seq_len, -1, 1), d_model, seq_len))
v <- ag_param(matrix(runif(d_model * seq_len, -1, 1), d_model, seq_len))

with_grad_tape({
  att  <- ag_flash_attention(q, k, v, n_heads = n_heads, causal = TRUE)
  loss <- ag_mse_loss(att, ag_tensor(matrix(0, d_model, seq_len)))
})
g_att <- backward(loss)
cat("dL/dq:", paste(dim(q$grad), collapse = " x "), "\n")

## -----------------------------------------------------------------------------
# Adam (default lr = 1e-3)
opt <- optimizer_adam(params, lr = 1e-3)

# SGD with momentum
opt_sgd <- optimizer_sgd(params, lr = 0.05, momentum = 0.9)

# AdamW: decoupled weight decay (also fused on the device, and under
# ag_capture_step())
opt_w <- optimizer_adamw(params, lr = 1e-3, weight_decay = 0.01)

# RMSprop, as in A2C / the DQN paper
opt_r <- optimizer_rmsprop(params, lr = 1e-3, momentum = 0, centered = FALSE)

## -----------------------------------------------------------------------------
BS <- 32L
n  <- ncol(x_tr)

ag_train(model)   # set training mode (enables dropout, batch norm train)
set.seed(1)

for (ep in seq_len(150L)) {
  perm <- sample(n)
  for (b in seq_len(ceiling(n / BS))) {
    idx <- perm[seq((b-1L)*BS + 1L, min(b*BS, n))]
    xb  <- ag_tensor(x_tr[, idx, drop = FALSE])
    yb  <- y_tr[, idx, drop = FALSE]

    with_grad_tape({
      loss <- ag_softmax_cross_entropy_loss(model$forward(xb), yb)
    })
    grads <- backward(loss)
    opt$step(grads)
    opt$zero_grad()
  }

  if (ep %% 50L == 0L)
    cat(sprintf("epoch %3d  loss %.4f\n", ep, loss$data[1]))
}

## -----------------------------------------------------------------------------
opt2 <- optimizer_adam(params, lr = 1e-3)

# Cosine annealing: lr goes from lr_max to lr_min over T_max epochs
sch_cos <- lr_scheduler_cosine(opt2, T_max = 150L, lr_min = 1e-5)

# Step decay: multiply lr by gamma every step_size epochs
sch_step <- lr_scheduler_step(opt2, step_size = 30L, gamma = 0.5)

# SGDR warm restarts: each cycle T_mult times longer than the last.
# T_mult only takes effect with restart = TRUE.
sch_sgdr <- lr_scheduler_cosine(opt2, T_max = 20L, lr_min = 1e-5,
                                restart = TRUE, T_mult = 2L)

# 1cycle: lr rises then falls, momentum (or Adam beta1) moves inversely
sch_1cyc <- lr_scheduler_onecycle(opt2, max_lr = 1e-2, total_steps = 150L)

# Cyclic: triangular by default, also "triangular2" and "exp_range"
sch_cyc <- lr_scheduler_cyclic(opt2, base_lr = 1e-4, max_lr = 1e-2,
                               step_size_up = 25L)

# Linear warmup, then cosine decay
sch_warm <- lr_scheduler_warmup_cosine(opt2, warmup_steps = 10L,
                                       total_steps = 150L)

# Call after each epoch:
# sch_cos$step()

## -----------------------------------------------------------------------------
with_grad_tape({
  loss <- ag_softmax_cross_entropy_loss(model$forward(ag_tensor(x_tr)), y_tr)
})
grads <- backward(loss)

# Clip global gradient norm to max_norm -- rescales every gradient by one
# factor, so their relative directions are preserved.
clip_grad_norm(params, grads, max_norm = 5.0)

# Element-wise alternative: clamp each value into [-clip_value, clip_value].
# Blunter than norm clipping, but it bounds every element individually.
clip_grad_value(params, grads, clip_value = 1.0)

# Catch NaN/Inf gradients where they appear, rather than after the weights
# have already been poisoned. action = "warn" (default), "stop" or "silent";
# max_abs additionally flags gradients that are merely oversized.
check_grad_anomaly(params, grads, action = "warn")

opt$step(grads)
opt$zero_grad()

## -----------------------------------------------------------------------------
dl <- ag_dataloader(x_tr, y_tr, batch_size = BS, shuffle = TRUE)

ag_train(model)
for (ep in seq_len(100L)) {
  for (batch in dl$epoch()) {
    with_grad_tape({
      loss <- ag_softmax_cross_entropy_loss(model$forward(batch$x), batch$y$data)
    })
    grads <- backward(loss)
    opt$step(grads);  opt$zero_grad()
  }
}

## -----------------------------------------------------------------------------
ag_eval(model)   # disables dropout, switches batch norm to inference stats

# Forward in chunks to avoid memory pressure
predict_cm <- function(mod, x_cm, chunk = 64L) {
  n   <- ncol(x_cm)
  out <- NULL
  for (s in seq(1L, n, by = chunk)) {
    e  <- min(s + chunk - 1L, n)
    lg <- mod$forward(ag_tensor(x_cm[, s:e, drop = FALSE]))$data
    ev <- exp(lg - apply(lg, 2, max))
    sm <- ev / colSums(ev)
    out <- if (is.null(out)) sm else cbind(out, sm)
  }
  out
}

probs <- predict_cm(model, x_vl)          # [3, 30]
preds <- apply(probs, 2, which.max)
truth <- apply(y_vl, 2, which.max)
cat(sprintf("Val accuracy: %.4f\n", mean(preds == truth)))

## -----------------------------------------------------------------------------
set.seed(7)
W1 <- ag_param(matrix(rnorm(64*4) * sqrt(2/4),  64, 4))
b1 <- ag_param(matrix(0.0, 64, 1))
W2 <- ag_param(matrix(rnorm(3*64) * sqrt(2/64),  3, 64))
b2 <- ag_param(matrix(0.0,  3, 1))

forward <- function(x)
  ag_add(ag_matmul(W2, ag_relu(ag_add(ag_matmul(W1, x), b1))), b2)

opt_raw <- optimizer_adam(list(W1=W1, b1=b1, W2=W2, b2=b2), lr = 1e-3)

for (ep in seq_len(200L)) {
  perm <- sample(n)
  for (b in seq_len(ceiling(n / BS))) {
    idx <- perm[seq((b-1L)*BS+1L, min(b*BS, n))]
    xb  <- ag_tensor(x_tr[, idx, drop = FALSE])
    yb  <- y_tr[, idx, drop = FALSE]
    with_grad_tape({ loss_r <- ag_softmax_cross_entropy_loss(forward(xb), yb) })
    gr <- backward(loss_r)
    opt_raw$step(gr);  opt_raw$zero_grad()
  }
}

## -----------------------------------------------------------------------------
# f16 on GPU, f32 on CPU
device <- tryCatch({ ag_device("gpu"); "gpu" }, error = function(e) "cpu")
ag_dtype(if (device == "gpu") "f16" else "f32")

# All subsequent ag_param / ag_tensor use the selected dtype

## -----------------------------------------------------------------------------
# Section 10 left the dtype at f16 on a GPU machine; the tape report is about
# bytes held, so pin f32 to keep the figures comparable across machines.
ag_dtype("f32")

x_r <- ag_tensor(matrix(rnorm(16 * 32), nrow = 16L))
W_r <- ag_param(matrix(rnorm(8 * 16) * 0.1, nrow = 8L))
y_r <- ag_tensor(matrix(0, 8L, 32L))

with_grad_tape({
  out_r  <- ag_relu(ag_matmul(W_r, x_r))
  loss_r <- ag_mse_loss(out_r, y_r)
})
backward(loss_r)

ag_tape_memory(top = 5)

## ----eval=FALSE---------------------------------------------------------------
# # WRONG: g1's buffer is gone by the time it is used
# with_grad_tape({ l1 <- f(x1) }); backward(l1); g1 <- W$grad
# with_grad_tape({ l2 <- f(x2) }); backward(l2); g2 <- W$grad
# total <- g1 + g2

## ----eval=FALSE---------------------------------------------------------------
# ggmlR:::ag_backward_graph(FALSE)     # backward as closures, not one graph
# ggmlR:::ag_backward_resident(FALSE)  # download gradients into R matrices

## -----------------------------------------------------------------------------
ag_device("cpu")
set.seed(1)
buf <- ag_buffer(rows = 6, capacity = 50)       # one column per transition
ag_buffer_write(buf, matrix(rnorm(6 * 20), 6, 20), col_offset = 0)

f <- ag_capture(function(idx) {
  x <- ag_get_rows(buf, idx)                    # 6 x B, no gradient
  list(obs = ag_slice_rows(x, 0, 3),            # rows 1..3
       act = ag_slice_rows(x, 3, 2))            # rows 4..5
}, params = list(buf))
batch <- f(idx = matrix(c(0, 7, 19), ncol = 1))
batch$act

ag_buffer_read(buf, col_offset = 0, k = 2)      # download a range
ag_buffer_free(buf)                             # release now

## -----------------------------------------------------------------------------
ag_device("cpu")
cnt <- ag_buffer(rows = 1, capacity = 1)
ag_buffer_write(cnt, matrix(0), col_offset = 0)

tick <- ag_capture(function(idx, inc) {          # a captured function needs inputs
  cur <- ag_get_rows(cnt, idx)                  # column 0
  ag_set_rows(cnt, idx, ag_add(cur, inc))
  NULL
}, params = list(cnt))
ag_capture_repeat(tick, 5L, idx = matrix(0), inc = matrix(1))
ag_buffer_read(cnt, col_offset = 0, k = 1)      # 5
ag_buffer_free(cnt)

## -----------------------------------------------------------------------------
set.seed(1)
Wp  <- ag_param(matrix(rnorm(3 * 4) * 0.5, 3, 4))   # 3 actions
act <- ag_capture(function(x, key) {
  lp <- ag_log_softmax(ag_matmul(Wp, x))            # [3, B]
  a  <- ag_sample_categorical(lp, key = key)        # [1, B]
  list(a = a, logp = ag_gather(lp, a))
}, params = list(Wp))
r <- act(x = matrix(rnorm(4 * 5), 4, 5), key = matrix(runif(2), 2, 1))
r$a

## -----------------------------------------------------------------------------
lstm <- ag_lstm(input_size = 4L, hidden_size = 8L)
xs   <- lapply(1:5, function(t) ag_tensor(matrix(rnorm(4 * 3), 4, 3)))  # T = 5, B = 3
r    <- lstm$forward(xs)

conv <- ag_conv2d_layer(1L, 4L, kernel_size = 3L, in_hw = c(8L, 8L))
conv$out_shape                                     # C, H, W of the output
y    <- conv$forward(ag_tensor(matrix(runif(64 * 2), 64, 2)))   # two 8x8 images

## -----------------------------------------------------------------------------
x  <- ag_tensor(matrix(runif(3 * 8 * 8 * 2), 3 * 8 * 8, 2))   # two RGB 8x8 images
w  <- ag_param(matrix(rnorm(4 * 3 * 3 * 3, sd = 0.1), 4))     # 4 filters 3x3
h  <- ag_conv2d(x, w, in_shape = c(3, 8, 8), kernel_size = 3, padding = 1)
hp <- ag_max_pool2d(h, in_shape = c(4, 8, 8), kernel_size = 2)  # 4 x 4 x 4
dim(as.matrix(hp))

## -----------------------------------------------------------------------------
pow <- ag_function(
  forward  = function(ctx, x, p) { ctx$save_for_backward(x = x); ctx$p <- p; x^p },
  backward = function(ctx, grad_output)
    list(x = grad_output * ctx$p * ctx$saved$x^(ctx$p - 1)))
xp <- ag_param(matrix(c(1, 2, 3, 4), 2))
with_grad_tape(loss <- ag_sum(pow(xp, 3)))
invisible(backward(loss))
xp$grad            # 3 * x^2

## -----------------------------------------------------------------------------
m <- ggml_model_sequential() |>
  ggml_layer_dense(16L, activation = "relu", input_shape = 4L) |>
  ggml_layer_dense(3L, activation = "softmax")
m <- ggml_compile(m, optimizer = "adam", loss = "categorical_crossentropy")
m <- ggml_fit(m, t(x_tr), t(y_tr), epochs = 5L, verbose = 0L)

trunk <- ag_from_nn(m)                       # an ag_sequential with m's weights
ag_eval(trunk)
p_ag  <- trunk$forward(ag_tensor(x_vl))$data # [3, 30], same as ggml_predict()
max(abs(t(p_ag) - ggml_predict(m, t(x_vl))))

## -----------------------------------------------------------------------------
T_ <- 6L; E <- 2L
rewards    <- matrix(1, T_, E)
values     <- matrix(0.5, T_, E)
terminated <- matrix(FALSE, T_, E); terminated[4, 1] <- TRUE
g <- ag_gae(rewards, values, terminated = terminated, last_value = 0.5,
            gamma = 0.99, lambda = 0.95)
round(g$advantages, 3)

