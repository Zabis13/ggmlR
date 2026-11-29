# Count nodes per time step of ag_lstm / ag_gru: tape ops (CPU, with_grad_tape)
# and ggml nodes in the ag_capture_step graphs (GPU: forward+backward graph and
# the optimizer graph). Per step = (count at T=32 - count at T=16) / 16, so the
# fixed part (loss, head, optimizer) cancels out.
#
# Usage: Rscript inst/scripts/count_ag_rnn_nodes.R
# Run before and after a change to the cells, compare the tables.

suppressMessages(library(ggmlR))
H <- 8L; IN <- 4L; B <- 3L
Ts <- c(16L, 32L)

tape_ops <- function(kind, n_t) {
  ag_device("cpu")
  set.seed(1)
  layer <- if (kind == "lstm") ag_lstm(IN, H) else ag_gru(IN, H)
  xs <- lapply(seq_len(n_t), function(t) ag_tensor(matrix(rnorm(IN * B), IN, B)))
  with_grad_tape({
    r <- layer$forward(xs)
    loss <- ag_sum(r$outputs[[n_t]])
  })
  ops <- vapply(ggmlR:::.ag_tape$nodes$get(),
                function(nd) if (is.null(nd$op)) "<closure>" else nd$op, character(1))
  ops
}

graph_nodes <- function(kind, n_t) {
  ag_device("gpu")
  ag_local_mode(graph = TRUE, matmul_precision = "f32")
  set.seed(1)
  layer <- if (kind == "lstm") ag_lstm(IN, H) else ag_gru(IN, H)
  head  <- ag_linear(H, 1L)
  ps  <- c(layer$parameters(), list(hW = head$W, hb = head$b))
  opt <- optimizer_adam(ps, lr = 0.01)
  st0 <- if (kind == "lstm") list(h = matrix(0, H, B), c = matrix(0, H, B)) else list(h = matrix(0, H, B))
  fn <- function(x, h, c, y) {
    xs <- lapply(seq_len(n_t) - 1L, function(t) ag_slice_rows(x, IN * t, IN))
    state <- if (kind == "lstm") list(h = h, c = c) else list(h = h)
    r <- layer$forward(xs, state = state)
    ag_mse_loss(head$forward(r$outputs[[n_t]]), y)
  }
  d <- list(x = matrix(rnorm(IN * n_t * B), IN * n_t, B), h = matrix(0, H, B),
            c = matrix(0, H, B), y = matrix(rnorm(B), 1, B))
  train <- ag_capture_step(fn, optimizer = opt)
  on.exit(ag_capture_free(train), add = TRUE)
  invisible(ggmlR:::.ag_capture_prof(reset = TRUE))
  for (k in 1:2) invisible(do.call(train, d))
  attr(ggmlR:::.ag_capture_prof(reset = TRUE), "nodes")
}

Sys.setenv(GGMLR_AG_CAPTURE_PROF = "1")
for (kind in c("lstm", "gru")) {
  cat(sprintf("\n=== %s (H=%d, in=%d, B=%d)\n", kind, H, IN, B))
  t16 <- tape_ops(kind, Ts[1]); t32 <- tape_ops(kind, Ts[2])
  per <- (table(factor(t32, levels = unique(c(t32, t16)))) -
          table(factor(t16, levels = unique(c(t32, t16))))) / (Ts[2] - Ts[1])
  cat(sprintf("tape ops per step: %g\n", (length(t32) - length(t16)) / (Ts[2] - Ts[1])))
  print(per[per != 0])
  g16 <- graph_nodes(kind, Ts[1]); g32 <- graph_nodes(kind, Ts[2])
  stages <- union(names(g16), names(g32))
  cat("ggml nodes per step by captured graph:\n")
  for (s in stages)
    cat(sprintf("  %-20s %6.2f   (T16 %d, T32 %d)\n", s,
                (g32[s] - g16[s]) / (Ts[2] - Ts[1]), as.integer(g16[s]), as.integer(g32[s])))
}
