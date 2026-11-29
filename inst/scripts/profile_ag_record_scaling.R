# Profile the recording of an LSTM training step (ag_capture_step) over several
# sequence lengths, to find which R functions grow faster than linearly in T.
# First call of the captured step = recording + one replay (profiled); later
# calls = replay only (timed, n_replay times, not profiled).
#
# Usage: Rscript inst/scripts/profile_ag_record_scaling.R [gpu|cpu]
# Output: /tmp/ag_record_prof/ (raw Rprof files + summary tables)

suppressMessages(library(ggmlR))
args <- commandArgs(trailingOnly = TRUE)
dev  <- if (length(args)) args[[1]] else "gpu"
Ts   <- c(64L, 128L, 256L, 512L)
reps <- as.integer(max(Ts) / Ts)   # equal total steps recorded per T
n_replay <- 5L
H <- 32L; IN <- 8L; B <- 16L
out_dir <- "/tmp/ag_record_prof"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

make_step <- function(n_t) {
  layer <- ag_lstm(IN, H, init = "torch")
  head  <- ag_linear(H, 1L)
  ps  <- c(layer$parameters(), list(hW = head$W, hb = head$b))
  opt <- optimizer_adam(ps, lr = 0.01)
  fn <- function(x, h, c, y) {
    xs <- lapply(seq_len(n_t) - 1L, function(t) ag_slice_rows(x, IN * t, IN))
    r  <- layer$forward(xs, state = list(h = h, c = c))
    ag_mse_loss(head$forward(r$outputs[[n_t]]), y)
  }
  list(train = ag_capture_step(fn, optimizer = opt),
       d = list(x = matrix(rnorm(IN * n_t * B), IN * n_t, B),
                h = matrix(0, H, B), c = matrix(0, H, B),
                y = matrix(rnorm(B), 1, B)))
}

ag_device(dev)
ag_local_mode(graph = TRUE, matmul_precision = "f32")
set.seed(1)

# warm-up (pipelines, caches) outside the profile
w <- make_step(8L); invisible(do.call(w$train, w$d)); ag_capture_free(w$train)

res <- list()
timing <- data.frame()
for (k in seq_along(Ts)) {
  n_t <- Ts[k]
  prof_file <- file.path(out_dir, sprintf("rprof_T%d.out", n_t))
  unlink(prof_file)
  t_first <- t_replay <- numeric(0)
  for (r in seq_len(reps[k])) {
    s <- make_step(n_t)
    gc()
    Rprof(prof_file, interval = 0.01, append = TRUE)
    t_first <- c(t_first, system.time(do.call(s$train, s$d))[["elapsed"]])
    Rprof(NULL)
    for (j in seq_len(n_replay))
      t_replay <- c(t_replay, system.time(do.call(s$train, s$d))[["elapsed"]])
    ag_capture_free(s$train)
  }
  sm <- summaryRprof(prof_file)
  st <- sm$by.self
  res[[k]] <- data.frame(fn = rownames(st),
                         v = 1000 * st$self.time / (reps[k] * n_t),
                         stringsAsFactors = FALSE)
  names(res[[k]])[2] <- sprintf("T%d", n_t)
  timing <- rbind(timing, data.frame(
    T = n_t, first_ms_step = 1000 * mean(t_first) / n_t,
    replay_ms_step_med = 1000 * median(t_replay) / n_t,
    replay_ms_step_min = 1000 * min(t_replay) / n_t,
    replay_ms_step_max = 1000 * max(t_replay) / n_t,
    n_replay = length(t_replay)))
  tot <- sm$by.total
  write.csv(data.frame(fn = rownames(tot), tot), row.names = FALSE,
            file.path(out_dir, sprintf("by_total_T%d.csv", n_t)))
}

cat(sprintf("dev=%s, H=%d, in=%d, B=%d\n", dev, H, IN, B))
print(timing, row.names = FALSE, digits = 3)
write.csv(timing, file.path(out_dir, "timing.csv"), row.names = FALSE)

m <- Reduce(function(a, b) merge(a, b, by = "fn", all = TRUE), res)
m[is.na(m)] <- 0
lo <- sprintf("T%d", min(Ts)); hi <- sprintf("T%d", max(Ts))
m$growth_ms <- m[[hi]] - m[[lo]]   # extra self time per step at the longest T
m <- m[order(-m$growth_ms), ]
write.csv(m, file.path(out_dir, "self_per_step.csv"), row.names = FALSE)
cat(sprintf("\nSelf time per recorded step (ms), sorted by growth %s -> %s:\n", lo, hi))
print(head(m, 20), row.names = FALSE, digits = 3)

# who calls c() at the top of the stack, per T
cat("\nCallers of c() (top frame), samples:\n")
for (n_t in Ts) {
  l <- readLines(file.path(out_dir, sprintf("rprof_T%d.out", n_t)))
  l <- l[startsWith(l, "\"c\" ")]
  callers <- vapply(strsplit(l, " ", fixed = TRUE),
                    function(p) if (length(p) > 1L) p[[2L]] else "?", character(1))
  tb <- sort(table(callers), decreasing = TRUE)
  cat(sprintf("  T%d: %s\n", n_t,
              if (length(tb)) paste(sprintf("%s=%d", names(tb), tb), collapse = ", ") else "none"))
}
cat(sprintf("\nFiles in %s\n", out_dir))
