#!/usr/bin/env Rscript
#
# Does the f16 graph backward pay off?
#
# One training step (forward + backward + Adam) on the same model, three ways:
#   f16 graph backward  vs  f16 closures  vs  f32 graph backward.
# The f16 graph backward reads the f16 forward snapshots with kernels that take
# f16 and accumulate in f32 (out_prod, norm/silu backward, im2col, pool2d_back,
# flash_attn_back); before it, an f16 tape always ran the R closures.
#
# Warm-up, then repeats; the median per step is reported. Each repeat is its own
# with_grad_tape (the tape is reset every step), and the loss is read back so
# the step has finished when the clock stops.
#
# Usage:  Rscript inst/scripts/measure_ag_f16_graph_backward.R [out.txt]
#
# Measured 2026-11-28, RX 9070 (RADV), median of 15 after 3 warm-up steps:
#   mlp_512   f16 graph 11 ms   f16 closures  26 ms (2.4x)   f32 graph 11 ms
#   mlp_1024  f16 graph  9 ms   f16 closures  53 ms (5.9x)   f32 graph  9 ms
#   cnn       f16 graph 21 ms   f16 closures 585 ms (28x)    f32 graph 20 ms
# So: f16 no longer falls off a cliff (the closures), but at these sizes f16 is
# no faster than f32 either -- the steps are launch-bound, not bandwidth-bound.

suppressMessages(library(ggmlR))
ag_device("gpu")
ag_backward_graph <- ggmlR:::ag_backward_graph   # internal: a probe, not API
ag_backward_path  <- ggmlR:::ag_backward_path

N_WARM <- 3L; N_REP <- 15L

models <- list(
  mlp_512 = list(
    make = function() ag_sequential(ag_linear(256L, 512L, activation = "relu"),
                                    ag_layer_norm(512L),
                                    ag_linear(512L, 512L, activation = "relu"),
                                    ag_linear(512L, 10L)),
    x = function() matrix(rnorm(256 * 128), 256, 128),
    y = function() diag(10)[, sample(10, 128, TRUE)]),
  mlp_1024 = list(
    make = function() ag_sequential(ag_linear(512L, 1024L, activation = "relu"),
                                    ag_linear(1024L, 1024L, activation = "relu"),
                                    ag_linear(1024L, 10L)),
    x = function() matrix(rnorm(512 * 256), 512, 256),
    y = function() diag(10)[, sample(10, 256, TRUE)]),
  cnn = list(
    make = function() {
      conv1 <- ag_conv2d_layer(3L, 16L, 3L, in_hw = c(32L, 32L), padding = 1L)
      conv2 <- ag_conv2d_layer(16L, 32L, 3L, in_hw = c(16L, 16L), padding = 1L)
      lin <- ag_linear(32L * 8L * 8L, 10L)
      env <- new.env()
      env$forward <- function(x) {
        h <- ag_max_pool2d(ag_relu(conv1$forward(x)), c(16L, 32L, 32L), 2L)
        h <- ag_max_pool2d(ag_relu(conv2$forward(h)), c(32L, 16L, 16L), 2L)
        lin$forward(h)
      }
      env$parameters <- function() c(conv1$parameters(), conv2$parameters(), lin$parameters())
      env
    },
    x = function() matrix(rnorm(3 * 32 * 32 * 64), ncol = 64),
    y = function() diag(10)[, sample(10, 64, TRUE)]))

step_time <- function(spec, dtype, graph) {
  old_dt <- ag_dtype(dtype); on.exit(ag_dtype(old_dt), add = TRUE)
  old_g <- ag_backward_graph(graph); on.exit(ag_backward_graph(old_g), add = TRUE)
  set.seed(1)
  m <- spec$make()
  opt <- optimizer_adam(m$parameters(), lr = 1e-3)
  x <- spec$x(); y <- spec$y()
  one <- function() {
    with_grad_tape({
      loss <- ag_softmax_cross_entropy_loss(m$forward(ag_tensor(x)), y)
    })
    opt$step(backward(loss)); opt$zero_grad()
    invisible(as.numeric(as.matrix(loss)))   # sync: the step is done
  }
  for (i in seq_len(N_WARM)) one()
  path <- ag_backward_path()
  t <- vapply(seq_len(N_REP), function(i) {
    t0 <- proc.time()[[3]]; one(); proc.time()[[3]] - t0
  }, numeric(1))
  list(ms = 1000 * median(t), path = path)
}

out <- character(0)
for (nm in names(models)) {
  r <- list(f16_graph   = step_time(models[[nm]], "f16", TRUE),
            f16_closure = step_time(models[[nm]], "f16", FALSE),
            f32_graph   = step_time(models[[nm]], "f32", TRUE))
  for (k in names(r))
    out <- c(out, sprintf("%-9s %-12s %8.2f ms   path: %s", nm, k, r[[k]]$ms, r[[k]]$path))
  out <- c(out, sprintf("%-9s f16 graph / f16 closures = %.2fx faster; f16 graph / f32 graph = %.2f",
                        nm, r$f16_closure$ms / r$f16_graph$ms, r$f16_graph$ms / r$f32_graph$ms), "")
}
writeLines(out)
args <- commandArgs(trailingOnly = TRUE)
if (length(args) >= 1L) writeLines(out, args[[1L]])
ag_device("cpu")
