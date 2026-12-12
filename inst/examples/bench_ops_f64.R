#!/usr/bin/env Rscript
# Rscript inst/examples/bench_ops_f64.R [repeats]
# Median wall time including transfers, excluding input generation.
suppressMessages(library(ggmlR))
args <- commandArgs(TRUE)
reps <- if (length(args)) as.integer(args[1]) else 5L
stopifnot(is.finite(reps), reps > 0L)
if (!ggml_vulkan_available() || ggml_vulkan_device_count() < 1L)
  stop("No Vulkan GPU")
ag_device("gpu")

# These helpers return NULL on failure instead of running on the CPU.
mm <- getFromNamespace(".ggmlr_gpu_matmul_f64", "ggmlR")
reduce <- getFromNamespace(".ggmlr_gpu_reduce_f64", "ggmlR")
elapsed <- function(f) {
  t0 <- Sys.time()
  value <- f()
  ms <- as.numeric(difftime(Sys.time(), t0, units = "secs")) * 1000
  if (is.null(value)) stop("FP64 Vulkan dispatch failed")
  ms
}

bench <- function(op, n, cpu, gpu) {
  ref <- cpu()
  out <- gpu()
  if (is.null(out)) stop(op, " failed on Vulkan at n=", n)
  stopifnot(identical(dim(ref), dim(out)), length(ref) == length(out))
  err <- max(abs(out - ref)) / max(1, max(abs(ref)))
  if (!is.finite(err) || err > 1e-9) stop(op, " failed at n=", n, ", error=", err)
  rm(ref, out)
  gc()
  times <- replicate(reps, c(elapsed(cpu), elapsed(gpu)))
  ms <- apply(times, 1, median)
  cat(sprintf("%-11s %9d %10.3f %10.3f %8.2fx %10.2e\n",
              op, n, ms[1], ms[2], ms[1] / ms[2], err))
}

cat("BLAS:", extSoftVersion()[["BLAS"]], "\n")
cat("FP64 median of", reps, "runs; n = matrix side or vector length\n")
cat(sprintf("%-11s %9s %10s %10s %9s %10s\n",
            "operation", "n", "CPU ms", "GPU ms", "CPU/GPU", "error"))
set.seed(42)
for (n in c(512L, 1024L, 2048L)) {
  a <- matrix(rnorm(n * n), n)
  b <- matrix(rnorm(n * n), n)
  bench("crossprod", n, function() crossprod(a, b), function() mm(a, b, trans_a = TRUE))
  bench("tcrossprod", n, function() tcrossprod(a, b), function() mm(a, b, trans_b = TRUE))
}
for (n in c(100000L, 1000000L, 10000000L)) {
  x <- rnorm(n)
  y <- rnorm(n)
  bench("dot", n, function() sum(x * y), function() reduce(x, y, 1L))
  bench("sum", n, function() sum(x), function() reduce(x, NULL, 0L))
  bench("mean", n, function() mean(x), function() reduce(x, NULL, 2L))
  bench("cumsum", n, function() cumsum(x), function() reduce(x, NULL, 3L))
}
ggml_vulkan_shutdown(hard = TRUE)
