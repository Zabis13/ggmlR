# The graph backward under an f16 compute dtype (stage 5 of the f16 backward).
#
# g, constants and gradients are F32; the f16 forward snapshots go to kernels
# that read f16 and accumulate in f32. Three things are checked per tape:
#   1. it runs as a graph (not the closures);
#   2. no ARITHMETIC node of the backward graph is F16 -- a rule that lets an
#      f16 snapshot lead a binary op would silently compute an intermediate in
#      f16; only layout nodes over a snapshot (reshape/view/permute/...) may be;
#   3. the gradients agree with the f16 closures (same rounded snapshots) AND
#      with the f32 graph (the full-precision reference): the closures alone
#      would not show a precision loss both f16 paths share.

skip_if_no_gpu_f16g <- function() {
  if (!ggml_vulkan_available() || ggml_vulkan_device_count() < 1L)
    skip("no Vulkan device")
}

bwd_graph  <- ggmlR:::ag_backward_graph
bwd_path   <- ggmlR:::ag_backward_path
bwd_state  <- ggmlR:::.ag_bwd
as_mat_f16 <- get(".ag_as_matrix", envir = asNamespace("ggmlR"))

# Layout ops an f16 snapshot may pass through before a kernel that reads f16.
F16_LAYOUT_OPS <- c("RESHAPE", "VIEW", "PERMUTE", "TRANSPOSE", "CONT", "CPY", "NONE")

# Gradients of `build()`'s params under (dtype, graph on/off); also the path
# and, on the graph run, the node types.
run_bwd <- function(build, dtype, graph) {
  old_dt <- ag_dtype(dtype); on.exit(ag_dtype(old_dt), add = TRUE)
  old_g  <- bwd_graph(graph); on.exit(bwd_graph(old_g), add = TRUE)
  bwd_state$record_types <- TRUE
  on.exit(bwd_state$record_types <- FALSE, add = TRUE)
  bwd_state$last_node_types <- NULL
  b <- build()
  backward(b$loss)
  list(grads = lapply(b$params, function(p) as_mat_f16(p$grad)),
       path = bwd_path(), types = bwd_state$last_node_types)
}

rel_diff <- function(a, b) {
  # a parameter the loss does not reach has a NULL gradient on every path
  max(mapply(function(x, y) {
    if (is.null(x) && is.null(y)) return(0)
    if (is.null(x) || is.null(y)) return(Inf)
    max(abs(x - y)) / max(1, max(abs(y)))
  }, a, b))
}

# The three checks above, plus the tolerances: f16 graph vs f16 closures (the
# same rounded snapshots, f32 vs double arithmetic) and vs the f32 graph (the
# f16 rounding of the forward itself).
check_f16_graph <- function(build, info, tol_closure = 2e-3, tol_f32 = 3e-2) {
  g16 <- run_bwd(build, "f16", TRUE)
  c16 <- run_bwd(build, "f16", FALSE)
  r32 <- run_bwd(build, "f32", TRUE)
  expect_identical(g16$path, "graph", info = info)
  f16_nodes <- grep(paste0(":", GGML_TYPE_F16, "$"), g16$types, value = TRUE)
  bad <- f16_nodes[!sub(":.*$", "", f16_nodes) %in% F16_LAYOUT_OPS]
  expect_length(bad, 0L)
  if (length(bad)) message(info, ": F16 arithmetic nodes: ", paste(unique(bad), collapse = ", "))
  expect_lt(rel_diff(g16$grads, c16$grads), tol_closure, label = paste(info, "vs f16 closures"))
  expect_lt(rel_diff(g16$grads, r32$grads), tol_f32, label = paste(info, "vs f32 graph"))
}

test_that("f16 graph backward: dense ops, losses, norms, shape ops", {
  skip_if_no_gpu_f16g()
  ag_device("gpu"); on.exit(ag_device("cpu"), add = TRUE)
  cases <- list(
    mlp_mse = function(x, W1, b1, W2) ag_mse_loss(
      ag_matmul(W2, ag_relu(ag_add(ag_matmul(W1, x), b1))), matrix(0.1, 3, 8)),
    softmax_ce = function(x, W1, b1, W2) ag_softmax_cross_entropy_loss(
      ag_matmul(W2, ag_silu(ag_add(ag_matmul(W1, x), b1))), diag(3)[, rep(1:3, length.out = 8)]),
    log_softmax_pow = function(x, W1, b1, W2) ag_sum(ag_pow(
      ag_sub(ag_log_softmax(ag_matmul(W2, ag_matmul(W1, x))), -3), 2)),
    softmax_log = function(x, W1, b1, W2) ag_mean(ag_log(
      ag_softmax(ag_scale(ag_matmul(W2, ag_transpose(ag_transpose(ag_matmul(W1, x)))), 0.5)))),
    norms = function(x, W1, b1, W2) {
      ln <- ag_layer_norm(6L); rn <- ag_rms_norm(6L)
      ag_mse_loss(ag_matmul(W2, rn$forward(ln$forward(ag_matmul(W1, x)))), matrix(0, 3, 8))
    },
    shapes = function(x, W1, b1, W2) {
      h <- ag_matmul(W1, x)                                   # [6, 8]
      h <- ag_concat_rows(ag_slice_rows(h, 0L, 4L), ag_slice_rows(h, 4L, 2L))
      # each column as a 2 x 3 block, axes swapped (prod(shape) = rows = 6)
      h <- ag_reshape(ag_permute(h, c(2L, 3L), c(2L, 1L)), 6L, 8L)
      ag_sum(ag_mul(ag_matmul(W2, h), ag_tensor(matrix(seq_len(24) / 24, 3, 8))))
    },
    cols = function(x, W1, b1, W2) {
      h <- ag_matmul(W1, x)                                   # [6, 8]
      # columns reordered through unequal slices joined in a different order
      h <- ag_concat_cols(ag_slice_cols(h, 5L, 3L), ag_slice_cols(h, 0L, 1L),
                          ag_slice_cols(h, 1L, 4L))
      ag_sum(ag_mul(ag_matmul(W2, h), ag_tensor(matrix(seq_len(24) / 24, 3, 8))))
    })
  for (nm in names(cases)) {
    f <- cases[[nm]]
    build <- function() {
      set.seed(71L)
      W1 <- ag_param(matrix(rnorm(30) * 0.4, 6, 5)); b1 <- ag_param(matrix(0.1, 6, 1))
      W2 <- ag_param(matrix(rnorm(18) * 0.4, 3, 6))
      x  <- ag_tensor(matrix(rnorm(40), 5, 8))
      loss <- NULL
      with_grad_tape({ loss <- f(x, W1, b1, W2) })
      list(loss = loss, params = list(W1, b1, W2))
    }
    check_f16_graph(build, nm)
  }
})

test_that("f16 graph backward: conv2d, pooling, batch_norm, conv_transpose2d", {
  skip_if_no_gpu_f16g()
  ag_device("gpu"); on.exit(ag_device("cpu"), add = TRUE)
  build <- function() {
    set.seed(72L)
    conv <- ag_conv2d_layer(2L, 3L, kernel_size = c(3L, 2L), in_hw = c(7L, 6L))
    bn   <- ag_batch_norm(3L * 2L * 2L)
    lin  <- ag_linear(12L, 2L)
    x <- ag_tensor(matrix(rnorm(2 * 7 * 6 * 4), ncol = 4))
    loss <- NULL
    with_grad_tape({
      h <- ag_max_pool2d(ag_relu(conv$forward(x)), c(3L, 5L, 5L), 2L)   # [3*2*2, 4]
      loss <- ag_mse_loss(lin$forward(bn$forward(h)), matrix(0, 2, 4))
    })
    list(loss = loss, params = c(conv$parameters(), list(bn$gamma), lin$parameters()))
  }
  check_f16_graph(build, "conv+pool+bn")

  build_t <- function() {
    set.seed(73L)
    ct <- ag_conv_transpose2d_layer(3L, 2L, kernel_size = 2L, in_hw = c(4L, 3L), stride = 2L)
    x <- ag_tensor(matrix(rnorm(3 * 4 * 3 * 2), ncol = 2))
    loss <- NULL
    with_grad_tape({ loss <- ag_sum(ag_mul(ct$forward(x), ct$forward(x))) })
    list(loss = loss, params = ct$parameters())
  }
  check_f16_graph(build_t, "conv_transpose2d")
})

test_that("f16 graph backward: embedding, scatter_add, avg pooling", {
  skip_if_no_gpu_f16g()
  ag_device("gpu"); on.exit(ag_device("cpu"), add = TRUE)
  build <- function() {
    set.seed(74L)
    emb <- ag_embedding(9L, 4L)
    W <- ag_param(matrix(rnorm(8) * 0.5, 2, 4))
    loss <- NULL
    with_grad_tape({
      e <- emb$forward(c(0L, 8L, 3L, 3L, 5L, 0L))                     # [4, 6]
      s <- ag_scatter_add(ag_matmul(W, e), c(1, 0, 1, 2, 2, 1), 3)    # [2, 3]
      loss <- ag_sum(ag_mul(s, s))
    })
    list(loss = loss, params = list(emb$weight, W))
  }
  check_f16_graph(build, "embedding+scatter")

  build_p <- function() {
    set.seed(75L)
    X <- ag_param(matrix(rnorm(2 * 6 * 5 * 3), ncol = 3))
    loss <- NULL
    with_grad_tape({ loss <- ag_sum(ag_pow(ag_avg_pool2d(X, c(2L, 6L, 5L), c(2L, 3L), padding = c(1L, 1L)), 2)) })
    list(loss = loss, params = list(X))
  }
  check_f16_graph(build_p, "avg_pool")
})

test_that("f16 graph backward: a tensor used twice sums its parts in F32", {
  skip_if_no_gpu_f16g()
  ag_device("gpu"); on.exit(ag_device("cpu"), add = TRUE)
  # W reaches the loss through two matmuls and an elementwise product with an
  # f16 snapshot: its gradient is the sum of three contributions.
  build <- function() {
    set.seed(76L)
    W <- ag_param(matrix(rnorm(12) * 0.5, 3, 4))
    x <- ag_tensor(matrix(rnorm(20), 4, 5)); y <- ag_tensor(matrix(rnorm(20), 4, 5))
    loss <- NULL
    with_grad_tape({
      a <- ag_matmul(W, x); b <- ag_matmul(W, y)
      loss <- ag_add(ag_sum(ag_mul(a, b)), ag_sum(ag_mul(W, W)))   # [3,5] and [3,4]: two sums
    })
    list(loss = loss, params = list(W))
  }
  check_f16_graph(build, "shared W")
})

test_that("f16 graph backward: flash attention matches the host path", {
  skip_if_no_gpu_f16g()
  ag_device("gpu"); on.exit(ag_device("cpu"), add = TRUE)
  for (causal in c(FALSE, TRUE)) {
    build <- function() {
      set.seed(77L)
      Wq <- ag_param(matrix(rnorm(64) * 0.3, 8, 8))
      Wk <- ag_param(matrix(rnorm(64) * 0.3, 8, 8))
      x  <- ag_tensor(matrix(rnorm(8 * 12), 8, 12))
      loss <- NULL
      with_grad_tape({
        o <- ag_flash_attention(ag_matmul(Wq, x), ag_matmul(Wk, x), x, n_heads = 2L,
                                causal = causal, batch = 2L)
        loss <- ag_mse_loss(o, matrix(0, 8, 12))
      })
      list(loss = loss, params = list(Wq, Wk))
    }
    check_f16_graph(build, paste("flash_attn causal =", causal), tol_closure = 5e-3)
  }
})

test_that("f16: an op outside the f16 whitelist sends the tape to the closures by name", {
  skip_if_no_gpu_f16g()
  ag_device("gpu"); on.exit(ag_device("cpu"), add = TRUE)
  old <- ggmlR:::.AG_BWD_GRAPH_OPS_F16
  ns <- asNamespace("ggmlR")
  unlockBinding(".AG_BWD_GRAPH_OPS_F16", ns)
  assign(".AG_BWD_GRAPH_OPS_F16", setdiff(old, "softmax"), envir = ns)
  on.exit({ assign(".AG_BWD_GRAPH_OPS_F16", old, envir = ns)
            lockBinding(".AG_BWD_GRAPH_OPS_F16", ns) }, add = TRUE)
  build <- function() {
    W <- ag_param(matrix(0.1, 3, 4)); x <- ag_tensor(matrix(1, 4, 2))
    loss <- NULL
    with_grad_tape({ loss <- ag_sum(ag_softmax(ag_matmul(W, x))) })
    list(loss = loss, params = list(W))
  }
  r <- run_bwd(build, "f16", TRUE)
  expect_match(r$path, "f16: op softmax has no f16 rule", fixed = TRUE)
})

test_that("an f16 model trains through the graph backward", {
  skip_if_no_gpu_f16g()
  ag_device("gpu"); on.exit(ag_device("cpu"), add = TRUE)
  old_dt <- ag_dtype("f16"); on.exit(ag_dtype(old_dt), add = TRUE)
  old_g <- bwd_graph(TRUE); on.exit(bwd_graph(old_g), add = TRUE)
  set.seed(78L)
  x <- t(scale(as.matrix(iris[, 1:4]))); y <- t(model.matrix(~ Species - 1, iris))
  m <- ag_sequential(ag_linear(4L, 16L, activation = "relu"), ag_batch_norm(16L),
                     ag_linear(16L, 3L))
  opt <- optimizer_adam(m$parameters(), lr = 1e-2)
  losses <- numeric(0); paths <- character(0)
  for (k in 1:30) {
    ii <- sample(150L, 32L)
    with_grad_tape({
      loss <- ag_softmax_cross_entropy_loss(m$forward(ag_tensor(x[, ii])), y[, ii])
    })
    opt$step(backward(loss)); opt$zero_grad()
    losses <- c(losses, as.numeric(as.matrix(loss)))
    paths <- c(paths, bwd_path())
  }
  expect_true(all(paths == "graph"))
  expect_true(all(is.finite(losses)))
  expect_lt(mean(tail(losses, 5)), mean(head(losses, 5)))
})
