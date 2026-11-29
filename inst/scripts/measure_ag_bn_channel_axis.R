# Batch norm per channel of an image in ag_*: is the cost of the two permutes
# worth a native channel axis in ag_batch_norm()?
#
#   Rscript inst/scripts/measure_ag_bn_channel_axis.R > /tmp/bn_channel_axis.txt
#
# ag_from_nn() converts batch_norm after conv_2d into a wrapper that permutes
# [W*H*C, N] (C slowest) to C fastest, reshapes to [C, W*H*N], runs
# ag_batch_norm and undoes both. A native channel axis would skip the
# permutes; its cost is what the same wrapper pays on data already laid out
# with C fastest (a sequence c(P, C): reshapes only). So, ONE variable:
#   permute  -- the image wrapper, c(H, W, C)
#   native   -- the same BN, the same element count, input C fastest, c(H*W, C)
# Forward (eval mode) and forward + backward (training mode), on the CPU and
# the GPU, alternating the two variants batch by batch in one process (an A/B
# across processes is not trustworthy on the RX 9070). A new tape per rep.
# Env: GGMLR_BN_REPS (default 20), GGMLR_BN_BATCHES (default 5).

suppressMessages(library(ggmlR))

reps    <- as.integer(Sys.getenv("GGMLR_BN_REPS", "20"))
batches <- as.integer(Sys.getenv("GGMLR_BN_BATCHES", "5"))
have_gpu <- ggml_vulkan_available() && ggml_vulkan_device_count() > 0L

sizes <- list(c(C = 16L, H = 32L, W = 32L, N = 32L),
              c(C = 64L, H = 16L, W = 16L, N = 64L),
              c(C = 128L, H = 8L, W = 8L, N = 128L))

make_variant <- function(kind, C, H, W) {
  bn <- ag_batch_norm(C)
  ishape <- if (kind == "permute") c(H, W, C) else c(H * W, C)
  ggmlR:::.ag_channel_bn_module(bn, ishape)
}

run_once <- function(mod, x, train) {
  if (train) {
    ag_train(mod)
    with_grad_tape({ loss <- ag_sum(mod$forward(x)) })
    backward(loss)
    invisible(ag_grad(mod$inner$gamma))        # sync: a [C, 1] read
  } else {
    ag_eval(mod)
    invisible(as.matrix(ggmlR:::.ag_data(ag_sum(mod$forward(x)))))
  }
}

time_batch <- function(mod, x, train) {
  t0 <- Sys.time()
  for (i in seq_len(reps)) run_once(mod, x, train)
  1000 * as.numeric(difftime(Sys.time(), t0, units = "secs")) / reps
}

cat(sprintf("ag batch norm per channel: permute vs native layout (%d reps x %d batches)\n",
            reps, batches))
cat(sprintf("gpu: %s\n\n", if (have_gpu) "yes" else "NO -- GPU rows skipped"))
cat(sprintf("%-6s %-9s %-18s %10s %10s %8s\n",
            "device", "pass", "C x H x W, N", "permute_ms", "native_ms", "ratio"))

for (dev in c("cpu", if (have_gpu) "gpu")) {
  ag_device(dev)
  for (s in sizes) {
    C <- s[["C"]]; H <- s[["H"]]; W <- s[["W"]]; N <- s[["N"]]
    set.seed(1L)
    xm <- matrix(rnorm(C * H * W * N), C * H * W, N)
    x  <- ag_tensor(xm, device = dev)
    mods <- list(permute = make_variant("permute", C, H, W),
                 native  = make_variant("native", C, H, W))
    for (train in c(FALSE, TRUE)) {
      for (k in names(mods)) run_once(mods[[k]], x, train)      # warm up
      tt <- list(permute = numeric(0), native = numeric(0))
      for (b in seq_len(batches)) for (k in names(mods))          # alternate A / B
        tt[[k]] <- c(tt[[k]], time_batch(mods[[k]], x, train))
      pm <- stats::median(tt$permute); nm <- stats::median(tt$native)
      cat(sprintf("%-6s %-9s %-18s %10.3f %10.3f %8.2f\n", dev,
                  if (train) "fwd+bwd" else "fwd",
                  sprintf("%dx%dx%d, %d", C, H, W, N), pm, nm, pm / nm))
    }
  }
}
ag_device("cpu")
cat("\nratio = permute / native: the share a native channel axis could save.\n")
