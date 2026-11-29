# Full sweep of the nn_* <-> ag_* conversion for recurrent layers, too long for
# testthat (tests/testthat/test-ag-from-nn.R keeps one case per check).
#
#   Rscript inst/scripts/check_ag_nn_convert.R
#
# For lstm and gru, T in 1, 5, 12, with and without return_sequences, on the
# CPU and (when there is a Vulkan device) the GPU:
#   - ag_from_nn(): ag forward vs ggml_predict(), batch N and batch 1;
#   - nn_from_ag(ag_from_nn()): predictions vs the original;
#   - gradcheck of every recurrent weight (CPU).
# Prints one row per case and exits with status 1 if any case fails.

suppressPackageStartupMessages(library(ggmlR))

tol_fwd <- 1e-4
tol_rt  <- 1e-5

fit <- function(m, x, n_out) {
  set.seed(1L)
  m <- ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
  y <- matrix(runif(dim(x)[1L] * n_out), dim(x)[1L], n_out)
  ggml_fit(m, x, y, epochs = 2, batch_size = 8, verbose = 0)
}
seq_x <- function(x) matrix(aperm(x, c(3, 2, 1)), ncol = dim(x)[1L])
ag_pred <- function(net, xa) {
  ag_eval(net)
  t(as.matrix(ggmlR:::.ag_data(net$forward(ag_tensor(xa)))))
}

gpu <- ggml_vulkan_available() && ggml_vulkan_device_count() >= 1L
devices <- c("cpu", if (gpu) "gpu")
if (gpu) old_prec <- ag_matmul_precision("f32")

rows <- list()
add_row <- function(case, check, err, tol) {
  rows[[length(rows) + 1L]] <<- data.frame(case = case, check = check,
                                           max_err = signif(err, 3),
                                           ok = is.finite(err) && err <= tol)
}

inp <- 3L; U <- 4L; N <- 8L
for (type in c("lstm", "gru")) for (T_ in c(1L, 5L, 12L)) for (rs in c(FALSE, TRUE)) {
  case <- sprintf("%s T=%d rs=%s", type, T_, rs)
  set.seed(100L + T_)
  x <- array(rnorm(N * T_ * inp), c(N, T_, inp))
  layer <- if (type == "lstm") ggml_layer_lstm else ggml_layer_gru
  m <- ggml_model_sequential() |> layer(U, return_sequences = rs, input_shape = c(T_, inp))
  if (rs) m <- ggml_layer_flatten(m)
  m <- m |> ggml_layer_dense(2L)
  ag_device("cpu")
  m <- fit(m, x, 2L)
  ref <- ggml_predict(m, x)

  for (dev in devices) {
    ag_device(dev)
    net <- ag_from_nn(m)
    add_row(case, paste0("ag_from_nn ", dev),
            max(abs(ag_pred(net, seq_x(x)) - ref)), tol_fwd)
    add_row(case, paste0("ag_from_nn ", dev, " batch 1"),
            max(abs(as.vector(ag_pred(net, seq_x(x[1L, , , drop = FALSE]))) - ref[1L, ])),
            tol_fwd)
    m2 <- nn_from_ag(net)
    ag_device("cpu")
    m2 <- ggml_compile(m2, optimizer = "adam", loss = "mse", backend = "cpu")
    add_row(case, paste0("round trip ", dev), max(abs(ggml_predict(m2, x) - ref)), tol_rt)
  }

  ag_device("cpu")
  net <- ag_from_nn(m)
  ps <- net$parameters()
  y0 <- matrix(0.5, 2L, N)
  for (nm in names(ps)[1:4]) {
    ok <- tryCatch(ag_gradcheck(
      function(ins) ag_mse_loss(net$forward(ag_tensor(seq_x(x))), y0),
      inputs = ps[nm], atol = 1e-3, quiet = TRUE), error = function(e) FALSE)
    add_row(case, paste0("gradcheck ", sub("^layer1_", "", nm)),
            if (isTRUE(ok)) 0 else NA_real_, 0)
  }
}
if (gpu) ag_matmul_precision(old_prec)
ag_device("cpu")

res <- do.call(rbind, rows)
print(res, row.names = FALSE)
cat(sprintf("\n%d / %d checks OK%s\n", sum(res$ok), nrow(res),
            if (gpu) "" else " (no Vulkan device: CPU only)"))
if (!all(res$ok)) quit(status = 1L)
