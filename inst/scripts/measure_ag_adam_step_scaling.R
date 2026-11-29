# Does optimizer_adam$step() grow faster than linearly (TODO.md section 3)?
#
# Times $step(grads) alone: one backward builds the gradients, then the step is
# called repeatedly with them (no zero_grad in between, so the gradients stay
# valid). Two sweeps, on the CPU and on the GPU:
#   A. number of parameters grows (each [128, 128]);
#   B. size grows (8 parameters of [d, d]).
# The column to read is ms per parameter (A) and ms per MB (B): if it grows
# along the sweep, the step is superlinear in that direction.
# GPU timings end with reading one parameter back, so queued work is finished.
#
# Usage: Rscript inst/scripts/measure_ag_adam_step_scaling.R
# Env:   GGMLR_ADAM_REPS (default 20), GGMLR_ADAM_WARMUP (default 3)

suppressMessages(library(ggmlR))
reps   <- as.integer(Sys.getenv("GGMLR_ADAM_REPS", "20"))
warmup <- as.integer(Sys.getenv("GGMLR_ADAM_WARMUP", "3"))
has_gpu <- ggml_vulkan_available() && ggml_vulkan_device_count() >= 1L
devs <- if (has_gpu) c("cpu", "gpu") else "cpu"

step_ms <- function(dev, n_par, d) {
  ag_device(dev)
  set.seed(1)
  ps <- lapply(seq_len(n_par), function(i) ag_param(matrix(rnorm(d * d), d, d)))
  loss <- NULL
  with_grad_tape({
    loss <- Reduce(ag_add, lapply(ps, function(p) ag_sum(ag_mul(p, p))))
  })
  grads <- backward(loss)
  opt <- optimizer_adam(ps, lr = 1e-3)
  for (i in seq_len(warmup)) opt$step(grads)
  invisible(as.matrix(ps[[1]]))
  t0 <- Sys.time()
  for (i in seq_len(reps)) opt$step(grads)
  invisible(as.matrix(ps[[1]]))
  list(ms = as.numeric(Sys.time() - t0, units = "secs") * 1000 / reps,
       resident = isTRUE(opt$resident))
}

cat(sprintf("reps = %d, warm-up = %d\n", reps, warmup))
for (dev in devs) {
  cat(sprintf("\n=== %s\n", dev))
  cat("A. n parameters of [128, 128]\n")
  cat("   n_par   ms/step   ms/param   resident\n")
  for (np in c(2L, 8L, 32L, 128L)) {
    r <- step_ms(dev, np, 128L)
    cat(sprintf("  %6d  %8.3f  %9.4f   %s\n", np, r$ms, r$ms / np, r$resident))
  }
  cat("B. 8 parameters of [d, d]\n")
  cat("       d   ms/step     ms/MB   resident\n")
  for (d in c(64L, 256L, 512L, 1024L)) {
    r <- step_ms(dev, 8L, d)
    mb <- 8 * d * d * 4 / 2^20
    cat(sprintf("  %6d  %8.3f  %8.4f   %s\n", d, r$ms, r$ms / mb, r$resident))
  }
}
ag_device("cpu")
