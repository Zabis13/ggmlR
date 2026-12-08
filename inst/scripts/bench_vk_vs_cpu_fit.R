# Speed of ggml_fit() training on Vulkan vs CPU over a grid of model sizes:
# when does the GPU win?
#
#   mlp   sequential dense 64 -> W -> W -> 10, W in 16/64/256/1024, batch 32/256/1024
#   cnn   sequential conv(F,3) -> maxpool 2 -> conv(F,3) -> flatten -> dense 10
#         on 32x32x3 images, F in 8/32/64, batch 32/128
#   func  functional input D -> dense 256 -> dense 10, D in 64/512, batch 256
#
# Metric: ms per training step in steady state, measured inside one fit of
# 1 + K epochs by ggml_callback_cost_tracker; epoch 1 (graph build,
# allocation, warm-up) is dropped. Two numbers per device: step = mean batch
# time, epoch = epoch wall time / steps (step + per-epoch work). speedup uses
# epoch, speedup_step uses step. Median of REPS repeats; Vulkan and CPU
# alternate inside one process (cross-process A/B on the RX 9070 is off by
# up to +-30%).
#
# Usage: Rscript inst/scripts/bench_vk_vs_cpu_fit.R
# Env:   BENCH_THREADS (CPU threads, default: physical cores), BENCH_REPS (3),
#        BENCH_K (extra epochs per measurement, 3)
# Output: table on stdout and a CSV in /tmp.

suppressMessages(library(ggmlR))
if (!isTRUE(ggml_vulkan_available())) stop("no Vulkan device")

THREADS <- as.integer(Sys.getenv("BENCH_THREADS",
                                 parallel::detectCores(logical = FALSE)))
REPS    <- as.integer(Sys.getenv("BENCH_REPS", "3"))
K       <- as.integer(Sys.getenv("BENCH_K", "3"))
STEPS   <- 32L                       # steps per epoch: n = STEPS * batch
ggml_set_n_threads(THREADS)
cat(sprintf("CPU threads %d, repeats %d, extra epochs %d, steps/epoch %d\n\n",
            THREADS, REPS, K, STEPS))

onehot <- function(cls, C) diag(C)[cls + 1L, , drop = FALSE]

build <- function(cfg, dev) {
  set.seed(1)
  m <- switch(cfg$family,
    mlp = ggml_model_sequential() |>
      ggml_layer_dense(cfg$size, activation = "relu", input_shape = 64L) |>
      ggml_layer_dense(cfg$size, activation = "relu") |>
      ggml_layer_dense(10L, activation = "softmax"),
    cnn = ggml_model_sequential() |>
      ggml_layer_conv_2d(cfg$size, 3L, activation = "relu", input_shape = c(32L, 32L, 3L)) |>
      ggml_layer_max_pooling_2d(2L) |>
      ggml_layer_conv_2d(cfg$size, 3L, activation = "relu") |>
      ggml_layer_flatten() |>
      ggml_layer_dense(10L, activation = "softmax"),
    func = {
      inp <- ggml_input(shape = cfg$size)
      out <- inp |> ggml_layer_dense(256L, activation = "relu") |>
        ggml_layer_dense(10L, activation = "softmax")
      ggml_model(inputs = inp, outputs = out)
    })
  ggml_compile(m, optimizer = "adam", loss = "categorical_crossentropy", backend = dev)
}

make_data <- function(cfg) {
  set.seed(2)
  n <- STEPS * cfg$batch
  x <- if (cfg$family == "cnn") array(runif(n * 32 * 32 * 3), c(n, 32L, 32L, 3L))
       else matrix(runif(n * (if (cfg$family == "mlp") 64L else cfg$size)), n)
  list(x = x, y = onehot(sample.int(10L, n, replace = TRUE) - 1L, 10L))
}

# One fit of 1 + K epochs, timed from inside by the cost tracker; epoch 1
# (graph build, allocation, warm-up) is dropped. Returns
#   step  = mean batch time (the training step alone)
#   epoch = epoch wall time / steps (the step plus per-epoch work: shuffle,
#           data upload, R loop, callbacks)
measure <- function(cfg, dev, d) {
  ct <- ggml_callback_cost_tracker(verbose = FALSE)
  ggml_fit(build(cfg, dev), d$x, d$y, epochs = 1L + K, batch_size = cfg$batch,
           verbose = 0L, callbacks = list(ct))
  h <- ct$history()[-1L, , drop = FALSE]
  c(step = mean(h$batch_ms_mean), epoch = mean(h$epoch_sec) / STEPS * 1e3)
}

GRID <- c(
  unlist(lapply(c(16L, 64L, 256L, 1024L), function(w)
    lapply(c(32L, 256L, 1024L), function(b) list(family = "mlp", size = w, batch = b))),
    recursive = FALSE),
  unlist(lapply(c(8L, 32L, 64L), function(f)
    lapply(c(32L, 128L), function(b) list(family = "cnn", size = f, batch = b))),
    recursive = FALSE),
  lapply(c(64L, 512L), function(dd) list(family = "func", size = dd, batch = 256L)))

rows <- list()
for (cfg in GRID) {
  d <- make_data(cfg)
  vk <- cpu <- matrix(NA_real_, REPS, 2L, dimnames = list(NULL, c("step", "epoch")))
  for (r in seq_len(REPS)) {
    vk[r, ]  <- measure(cfg, "vulkan", d)
    cpu[r, ] <- measure(cfg, "cpu", d)
  }
  vm <- apply(vk, 2, median); cm <- apply(cpu, 2, median)
  row <- data.frame(model = cfg$family, size = cfg$size, batch = cfg$batch,
                    vk_step = round(vm[["step"]], 3), vk_epoch = round(vm[["epoch"]], 3),
                    cpu_step = round(cm[["step"]], 3), cpu_epoch = round(cm[["epoch"]], 3),
                    vk_spread = round(diff(range(vk[, "epoch"])) / vm[["epoch"]], 2),
                    speedup = round(cm[["epoch"]] / vm[["epoch"]], 2),
                    speedup_step = round(cm[["step"]] / vm[["step"]], 2))
  print(row, row.names = FALSE)
  rows[[length(rows) + 1L]] <- row
  gc()
}

res <- do.call(rbind, rows)
cat("\n================ SUMMARY (ms per step; speedup = CPU / Vulkan by epoch time, speedup_step by batch time) ================\n")
print(res, row.names = FALSE)
cat("\nVulkan faster (speedup > 1):\n")
for (fam in unique(res$model)) {
  r <- res[res$model == fam & res$speedup > 1, ]
  cat(sprintf("  %-5s %s\n", fam,
              if (!nrow(r)) "never in this grid"
              else paste(sprintf("size %d / batch %d (%.1fx)", r$size, r$batch, r$speedup),
                         collapse = ", ")))
}
out <- sprintf("/tmp/bench_vk_vs_cpu_fit_%s.csv", format(Sys.time(), "%Y%m%d_%H%M%S"))
write.csv(res, out, row.names = FALSE)
cat("\nCSV:", out, "\n")
