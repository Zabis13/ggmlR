# Load check of ag_from_nn() on functional models: big graphs and a long
# training run, on the CPU and (when present) the GPU.
#
#   Rscript inst/scripts/check_ag_from_nn_functional_load.R 2>&1 | tee <durable dir>/fn_load.log
#
# Keep the log out of /tmp: a VRAM overflow on amdgpu / RADV can hang the
# machine. The script stops itself when VRAM use passes GGMLR_LOAD_VRAM_MAX
# (default 0.85) of the total -- read from sysfs before every step -- but that
# is a soft guard; for big settings run it under the external VRAM guard too.
#
# Part 1, parity at scale (ag forward vs ggml_predict, same weights) and the
# parameter count (the expected number, no tensor listed twice):
#   residual MLP   K blocks of dense + add, width W     (deep chain of adds)
#   conv residual  K conv blocks + add on an image       (adds on 3-D shapes)
#   shared deep    one dense applied K times             (one set of weights)
#   wide concat    B branches concatenated               (many-input node)
# Part 2, training under load: the converted residual MLP trained STEPS steps
# with optimizer_adam; checks a finite, falling loss and that host RSS and
# VRAM do not keep growing (last quarter vs second quarter of the run).
#
# Env (defaults): GGMLR_LOAD_K (16), GGMLR_LOAD_W (256), GGMLR_LOAD_N (256),
# GGMLR_LOAD_BRANCHES (8), GGMLR_LOAD_STEPS (300), GGMLR_LOAD_VRAM_MAX (0.85),
# GGMLR_LOAD_DRM (card1).
# Exits with status 1 if any check fails.

suppressMessages(library(ggmlR))

env_int <- function(nm, d) as.integer(Sys.getenv(nm, d))
K        <- env_int("GGMLR_LOAD_K", "16")
Wd       <- env_int("GGMLR_LOAD_W", "256")
N        <- env_int("GGMLR_LOAD_N", "256")
BR       <- env_int("GGMLR_LOAD_BRANCHES", "8")
STEPS    <- env_int("GGMLR_LOAD_STEPS", "300")
VRAM_MAX <- as.numeric(Sys.getenv("GGMLR_LOAD_VRAM_MAX", "0.85"))
drm      <- file.path("/sys/class/drm", Sys.getenv("GGMLR_LOAD_DRM", "card1"), "device")

have_gpu <- ggml_vulkan_available() && ggml_vulkan_device_count() > 0L
devices  <- c("cpu", if (have_gpu) "gpu")
if (have_gpu) old_prec <- ag_matmul_precision("f32")

vram <- function() {                    # c(used, total) in bytes, NA without sysfs
  rd <- function(f) {
    p <- file.path(drm, f)
    if (file.exists(p)) as.numeric(readLines(p, warn = FALSE)) else NA_real_
  }
  c(rd("mem_info_vram_used"), rd("mem_info_vram_total"))
}
guard <- function(where) {
  v <- vram()
  if (all(is.finite(v)) && v[1L] / v[2L] > VRAM_MAX) {
    cat(sprintf("\nSTOP: VRAM %.1f / %.1f GB (> %.0f%%) at %s\n",
                v[1L] / 1e9, v[2L] / 1e9, 100 * VRAM_MAX, where))
    quit(status = 2L)
  }
}
rss_mb <- function() {
  s <- grep("^VmRSS:", readLines("/proc/self/status"), value = TRUE)
  as.numeric(gsub("[^0-9]", "", s)) / 1024
}

fit <- function(m, x, n_out) {
  set.seed(1L)
  m <- ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
  y <- matrix(runif(dim(x)[1L] * n_out), dim(x)[1L], n_out)
  ggml_fit(m, x, y, epochs = 1, batch_size = min(32L, dim(x)[1L]), verbose = 0)
}
ag_pred <- function(net, xa) {
  ag_eval(net)
  ag_pass_scope(t(as.matrix(ggmlR:::.ag_data(net$forward(ag_tensor(xa))))))
}

rows <- list()
add_row <- function(part, case, dev, value, ok, note = "") {
  rows[[length(rows) + 1L]] <<- data.frame(part = part, case = case, device = dev,
                                           value = signif(value, 3), ok = ok, note = note)
  cat(sprintf("  %-9s %-16s %-4s %10.3g %-5s %s\n", part, case, dev, value, ok, note))
}

# ---- models -----------------------------------------------------------------

residual_mlp <- function() {
  inp <- ggml_input(shape = 32L)
  h <- inp |> ggml_layer_dense(Wd, activation = "relu")
  for (k in seq_len(K)) {
    b <- h |> ggml_layer_dense(Wd, activation = "relu") |> ggml_layer_dense(Wd)
    h <- ggml_layer_add(list(h, b))
  }
  ggml_model(inputs = inp, outputs = h |> ggml_layer_dense(4L))
}
conv_residual <- function() {
  inp <- ggml_input(shape = c(16L, 16L, 8L))
  h <- inp |> ggml_layer_conv_2d(16L, kernel_size = 3L, padding = "same", activation = "relu")
  for (k in seq_len(max(2L, K %/% 4L))) {
    b <- h |> ggml_layer_conv_2d(16L, kernel_size = 3L, padding = "same", activation = "relu") |>
      ggml_layer_conv_2d(16L, kernel_size = 3L, padding = "same")
    h <- ggml_layer_add(list(h, b))
  }
  ggml_model(inputs = inp, outputs = h |> ggml_layer_global_average_pooling_2d() |>
                                         ggml_layer_dense(4L))
}
shared_deep <- function() {
  inp <- ggml_input(shape = 64L)
  s <- ggml_dense(64L, activation = "tanh")
  h <- inp
  for (k in seq_len(K)) h <- ggml_apply(h, s)
  ggml_model(inputs = inp, outputs = h |> ggml_layer_dense(4L))
}
wide_concat <- function() {
  inp <- ggml_input(shape = 32L)
  br <- lapply(seq_len(BR), function(b) inp |> ggml_layer_dense(8L + 4L * b, activation = "relu"))
  ggml_model(inputs = inp, outputs = ggml_layer_concatenate(br) |> ggml_layer_dense(4L))
}

cases <- list(
  residual_mlp  = list(build = residual_mlp, n_params = 2L * (2L * K + 2L),
                       x = function() matrix(rnorm(N * 32), N, 32),
                       xa = function(x) t(x)),
  conv_residual = list(build = conv_residual, n_params = 2L * (2L * max(2L, K %/% 4L) + 2L),
                       x = function() array(rnorm(64 * 16 * 16 * 8), c(64L, 16L, 16L, 8L)),
                       xa = function(x) matrix(aperm(x, c(3, 2, 4, 1)), ncol = dim(x)[1L])),
  shared_deep   = list(build = shared_deep, n_params = 4L,           # one shared dense + head
                       x = function() matrix(rnorm(N * 64), N, 64),
                       xa = function(x) t(x)),
  wide_concat   = list(build = wide_concat, n_params = 2L * (BR + 1L),
                       x = function() matrix(rnorm(N * 32), N, 32),
                       xa = function(x) t(x))
)

cat(sprintf("ag_from_nn functional load check: K=%d W=%d N=%d branches=%d steps=%d, gpu: %s\n\n",
            K, Wd, N, BR, STEPS, if (have_gpu) "yes" else "no"))
cat("Part 1: parity at scale (max |ag - ggml_predict|; forward ms)\n")

for (nm in names(cases)) {
  cs <- cases[[nm]]
  set.seed(7L)
  x <- cs$x()
  ag_device("cpu")
  m <- fit(cs$build(), x, 4L)
  ref <- ggml_predict(m, x, batch_size = dim(x)[1L])
  xa <- cs$xa(x)
  for (dev in devices) {
    guard(paste(nm, dev))
    ag_device(dev)
    net <- ag_from_nn(m)
    t0 <- Sys.time()
    got <- ag_pred(net, xa)
    ms <- 1000 * as.numeric(difftime(Sys.time(), t0, units = "secs"))
    err <- max(abs(got - ref))
    tol <- if (dev == "gpu") 1e-3 else 1e-4
    add_row("parity", nm, dev, err, is.finite(err) && err <= tol, sprintf("%.0f ms", ms))
    # every weight listed, each once: a lost or doubled parameter would leave
    # layers untrained or stepped twice, with the forward still right
    ps <- net$parameters()
    n_p <- length(ps)
    n_u <- length(unique(vapply(ps, function(p) as.character(p$id), character(1))))
    add_row("params", nm, dev, n_p, n_p == cs$n_params && n_u == n_p,
            sprintf("expected %d, unique %d", cs$n_params, n_u))
    rm(net); gc(verbose = FALSE)
  }
}

cat("\nPart 2: training the converted residual MLP\n")
set.seed(8L)
x <- matrix(rnorm(N * 32), N, 32)
ag_device("cpu")
m <- fit(residual_mlp(), x, 4L)
target <- matrix(sin(rowSums(x[, 1:4])), N, 4L)       # a learnable signal
for (dev in devices) {
  ag_device(dev)
  net <- ag_from_nn(m)
  ag_train(net)
  opt <- optimizer_adam(net$parameters(), lr = 1e-3)
  xa <- ag_tensor(t(x)); ya <- t(target)
  losses <- numeric(STEPS); rss <- numeric(STEPS); vr <- numeric(STEPS)
  t0 <- Sys.time()
  for (s in seq_len(STEPS)) {
    if (s %% 25L == 1L) guard(sprintf("train %s step %d", dev, s))
    with_grad_tape({ loss <- ag_mse_loss(net$forward(xa), ya) })
    opt$step(backward(loss)); opt$zero_grad()
    losses[s] <- as.numeric(ggmlR:::.ag_data(loss))
    rss[s] <- rss_mb(); vr[s] <- vram()[1L] / 2^20
  }
  sec <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  q2 <- seq(STEPS %/% 4L + 1L, STEPS %/% 2L); q4 <- seq(3L * STEPS %/% 4L + 1L, STEPS)
  add_row("train", "loss finite", dev, sum(!is.finite(losses)), all(is.finite(losses)),
          "non-finite steps")
  add_row("train", "loss falls", dev, losses[STEPS] / losses[1L],
          is.finite(losses[STEPS]) && losses[STEPS] < losses[1L],
          sprintf("%.4g -> %.4g, %.1f ms/step", losses[1L], losses[STEPS], 1000 * sec / STEPS))
  g_rss <- median(rss[q4]) - median(rss[q2])
  add_row("train", "host RSS growth", dev, g_rss, g_rss < 200,
          sprintf("MB, %.0f -> %.0f", median(rss[q2]), median(rss[q4])))
  if (dev == "gpu" && all(is.finite(vr))) {
    g_vr <- median(vr[q4]) - median(vr[q2])
    add_row("train", "VRAM growth", dev, g_vr, g_vr < 200,
            sprintf("MB, %.0f -> %.0f", median(vr[q2]), median(vr[q4])))
  }
  rm(net, opt); gc(verbose = FALSE)
}
if (have_gpu) ag_matmul_precision(old_prec)
ag_device("cpu")

res <- do.call(rbind, rows)
cat(sprintf("\n%d / %d checks OK\n", sum(res$ok), nrow(res)))
if (!all(res$ok)) quit(status = 1L)
