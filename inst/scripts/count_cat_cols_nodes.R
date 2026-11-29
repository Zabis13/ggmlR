# Tape ops and ggml nodes of a column join of T step outputs: rltoolsR's
# ppo_rec_cat_cols (transpose each, rbind in a balanced tree, transpose back;
# copied here as it is) against ag_concat_cols (one tape node). Same model
# around it: T outputs W %*% x_t ([H, B] each), joined to [H, T*B], weighted sum.
# ggml nodes are those of the ag_capture_step forward+backward graph (GPU).
#
# Usage: Rscript inst/scripts/count_cat_cols_nodes.R

suppressMessages(library(ggmlR))
H <- 16L; B <- 8L

old_cat <- function(xs) {                       # rltoolsR ppo_rec_cat_cols
  ts <- lapply(xs, ag_transpose)
  while (length(ts) > 1L) {
    n <- length(ts)
    nxt <- lapply(seq(1L, n - 1L, by = 2L), function(i) ag_concat_rows(ts[[i]], ts[[i + 1L]]))
    if (n %% 2L == 1L) nxt <- c(nxt, ts[n])
    ts <- nxt
  }
  ag_transpose(ts[[1L]])
}
new_cat <- function(xs) ag_concat_cols(xs)

model <- function(cat_fn, n_t) {
  W <- ag_param(matrix(rnorm(H * H) * 0.1, H, H))
  M <- matrix(seq_len(H * n_t * B) / (H * n_t * B), H, n_t * B)
  fn <- function(x, m) {
    xs <- lapply(seq_len(n_t) - 1L, function(t) ag_matmul(W, ag_slice_rows(x, H * t, H)))
    ag_sum(ag_mul(cat_fn(xs), m))
  }
  list(fn = fn, W = W, d = list(x = matrix(rnorm(H * n_t * B), H * n_t, B), m = M))
}

tape_ops <- function(cat_fn, n_t) {
  ag_device("cpu"); set.seed(1)
  m <- model(cat_fn, n_t)
  args <- lapply(m$d, ag_tensor)
  with_grad_tape(loss <- do.call(m$fn, args))
  ops <- vapply(ggmlR:::.ag_tape$nodes$get(), function(nd) nd$op %||% "<closure>", character(1))
  list(n = length(ops), loss = as.numeric(as.matrix(loss)))
}

graph_nodes <- function(cat_fn, n_t) {
  ag_device("gpu"); ag_local_mode(graph = TRUE, matmul_precision = "f32"); set.seed(1)
  m <- model(cat_fn, n_t)
  opt <- optimizer_adam(list(m$W), lr = 1e-3)
  train <- ag_capture_step(m$fn, optimizer = opt)
  on.exit(ag_capture_free(train), add = TRUE)
  t0 <- Sys.time(); invisible(do.call(train, m$d))
  rec_ms <- as.numeric(Sys.time() - t0, units = "secs") * 1000
  invisible(ggmlR:::.ag_capture_prof(reset = TRUE))
  invisible(do.call(train, m$d))
  nodes <- attr(ggmlR:::.ag_capture_prof(reset = TRUE), "nodes")
  list(nodes = unname(nodes[grep("fwd", names(nodes))]), rec_ms = rec_ms)
}

`%||%` <- function(a, b) if (is.null(a)) b else a
Sys.setenv(GGMLR_AG_CAPTURE_PROF = "1")
has_gpu <- ggml_vulkan_available() && ggml_vulkan_device_count() >= 1L
cat(sprintf("H = %d, B = %d\n", H, B))
cat("    T  | tape ops old  new | ggml fwd+bwd old  new | first call (record) ms old  new | loss equal\n")
for (n_t in c(16L, 64L, 128L)) {
  to <- tape_ops(old_cat, n_t); tn <- tape_ops(new_cat, n_t)
  go <- gn <- list(nodes = NA, rec_ms = NA)
  if (has_gpu) { go <- graph_nodes(old_cat, n_t); gn <- graph_nodes(new_cat, n_t) }
  cat(sprintf("  %4d  |   %6d %6d  |    %7s %7s     |      %8.1f %8.1f        | %s\n",
              n_t, to$n, tn$n, go$nodes, gn$nodes, go$rec_ms, gn$rec_ms,
              isTRUE(all.equal(to$loss, tn$loss, tolerance = 1e-6))))
}
ag_device("cpu")
