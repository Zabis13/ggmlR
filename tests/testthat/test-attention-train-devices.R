# Attention trains on the CPU and on Vulkan, and both devices follow the same
# loss curve from the same initial weights and batch order. The functional
# layer (ggml_layer_attention through ggml_fit) and the autograd module
# (ag_multihead_attention) are separate code paths, so each is checked.
# Vulkan matmuls run f16 tiles by default, so the curves agree to a few
# percent, not bit for bit.

attn_task <- function(n = 64L, vocab = 20L, slen = 6L) {
  set.seed(7L)
  # The class says whether token 1 occurs in the sequence.
  x   <- matrix(sample(2:(vocab - 1L), n * slen, replace = TRUE), nrow = n)
  lab <- sample(c(0L, 1L), n, replace = TRUE)
  for (i in seq_len(n)) if (lab[i] == 1L) x[i, sample(slen, 1)] <- 1L
  y <- matrix(0, n, 2L)
  y[cbind(seq_len(n), lab + 1L)] <- 1
  list(x = x, y = y, vocab = vocab, slen = slen)
}

attn_fit_curve <- function(backend, d) {
  set.seed(3L)                                     # init_seed of the model
  inp <- ggml_input(shape = d$slen, dtype = "int32")
  out <- inp |>
    ggml_layer_embedding(vocab_size = d$vocab, dim = 16L) |>
    ggml_layer_attention(d_model = 16L, n_heads = 2L) |>
    ggml_layer_sequence_pooling(mode = "mean") |>
    ggml_layer_dense(2L, activation = "softmax")
  m <- ggml_compile(ggml_model(inputs = inp, outputs = out), optimizer = "adam",
                    loss = "categorical_crossentropy", backend = backend)
  fit <- ggml_fit(m, d$x, d$y, epochs = 20L, batch_size = 8L, shuffle = FALSE,
                  verbose = 0L)
  fit$history$train_loss
}

ag_mha_curve <- function(device, steps = 30L) {
  ag_device(device)
  on.exit(ag_device("cpu"), add = TRUE)
  set.seed(5L)
  d_model <- 16L; seq_len <- 6L
  mha <- ag_multihead_attention(d_model, n_heads = 2L)
  opt <- optimizer_adam(mha$parameters(), lr = 1e-2)
  x_mat <- matrix(rnorm(d_model * seq_len), d_model, seq_len)
  # A target attention can reach: the input mixed across positions.
  y_mat <- x_mat %*% matrix(1 / seq_len, seq_len, seq_len)
  losses <- numeric(steps)
  for (i in seq_len(steps)) {
    with_grad_tape({
      loss <- ag_mse_loss(mha$forward(ag_tensor(x_mat)), y_mat)
    })
    grads <- backward(loss)
    opt$step(grads)
    opt$zero_grad()
    losses[i] <- as.numeric(ggmlR:::.ag_data(loss))
  }
  losses
}

expect_curves_agree <- function(cpu, gpu, tol) {
  expect_true(all(is.finite(gpu)))
  expect_equal(length(gpu), length(cpu))
  expect_lt(max(abs(gpu - cpu) / pmax(abs(cpu), 1e-3)), tol)
}

test_that("functional attention trains on the CPU", {
  tl <- attn_fit_curve("cpu", attn_task())
  expect_true(all(is.finite(tl)))
  expect_lt(tl[length(tl)], 0.9 * tl[1])
})

test_that("functional attention trains on Vulkan along the CPU curve", {
  skip_if_no_gpu()
  d   <- attn_task()
  cpu <- attn_fit_curve("cpu", d)
  gpu <- attn_fit_curve("vulkan", d)
  expect_lt(gpu[length(gpu)], 0.9 * gpu[1])
  expect_curves_agree(cpu, gpu, 0.05)
})

test_that("ag_multihead_attention trains on the CPU", {
  l <- ag_mha_curve("cpu")
  expect_lt(l[length(l)], 0.5 * l[1])
})

test_that("ag_multihead_attention trains on the GPU along the CPU curve", {
  skip_if_no_gpu()
  old <- ag_matmul_precision("f32")
  on.exit(ag_matmul_precision(old), add = TRUE)
  cpu <- ag_mha_curve("cpu")
  gpu <- ag_mha_curve("gpu")
  expect_lt(gpu[length(gpu)], 0.5 * gpu[1])
  expect_curves_agree(cpu, gpu, 0.02)
})
