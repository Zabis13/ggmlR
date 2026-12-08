# Real-scenario checks of the features added in early December 2026:
#   1 augment     ggml_augment_flip/crop/rotate, ggml_augmenter, ggml_fit(augment=)
#   2 checkpoint  ggml_callback_model_checkpoint, ggml_fit(resume=), cost tracker
#   3 losses      sparse cross-entropy, loss_ext (label smoothing, focal), custom loss
#   4 serialize   ggml_serialize_model / ggml_unserialize_model, bundle, save/load
#   5 quantize    ggml_quantize_auto
#   6 deploy      ggml_vetiver_model handler, ggml_plumber_api handler
#   7 generator   functional ggml_fit(generator=), multi-input generator
#
# Every scenario runs on Vulkan (when available) and, where it is cheap, on the
# CPU. Each check is recorded; the end prints a table: scenario, device,
# passed/total checks, time and the first failure.
#
# Usage: Rscript inst/scripts/check_new_features_2026_12.R

suppressMessages(library(ggmlR))
ggml_set_n_threads(2L)

HAS_VK  <- isTRUE(tryCatch(ggml_vulkan_available(), error = function(e) FALSE))
DEVICES <- c(if (HAS_VK) "vulkan", "cpu")
cat("devices:", paste(DEVICES, collapse = ", "), "\n\n")

# ---- harness -------------------------------------------------------------------

RESULTS <- list()
.cur <- NULL

chk <- function(ok, what) {
  ok <- isTRUE(ok)
  .cur$n <<- .cur$n + 1L
  if (ok) .cur$pass <<- .cur$pass + 1L
  else if (is.na(.cur$first_fail)) .cur$first_fail <<- what
  cat(sprintf("    [%s] %s\n", if (ok) "PASS" else "FAIL", what))
  invisible(ok)
}

scenario <- function(name, device, expr) {
  cat(sprintf("== %s [%s]\n", name, device))
  .cur <<- list(n = 0L, pass = 0L, first_fail = NA_character_)
  t0 <- ggml_time_us()
  err <- tryCatch({ force(expr); NA_character_ },
                  error = function(e) conditionMessage(e))
  if (!is.na(err)) cat("    [ERROR]", err, "\n")
  RESULTS[[length(RESULTS) + 1L]] <<- data.frame(
    scenario = name, device = device,
    passed = .cur$pass, total = .cur$n,
    status = if (!is.na(err)) "ERROR" else if (.cur$pass == .cur$n) "OK" else "FAIL",
    sec = round((ggml_time_us() - t0) / 1e6, 2),
    first_problem = if (!is.na(err)) paste("error:", err) else .cur$first_fail,
    stringsAsFactors = FALSE)
}

skip_scenario <- function(name, device, why) {
  cat(sprintf("== %s [%s]: SKIP (%s)\n", name, device, why))
  RESULTS[[length(RESULTS) + 1L]] <<- data.frame(
    scenario = name, device = device, passed = 0L, total = 0L, status = "SKIP",
    sec = 0, first_problem = why, stringsAsFactors = FALSE)
}

acc <- function(pred, y) mean(max.col(pred, ties.method = "first") == max.col(y, ties.method = "first"))

# Tabular data: 3 classes from a linear rule on 4 features.
tab_data <- function(n, seed = 2L) {
  set.seed(seed)
  x <- matrix(runif(n * 4L), n, 4L)
  cls <- as.integer((x[, 1] + 2 * x[, 2] + x[, 3]) * 3 / 4) %% 3L
  list(x = x, cls = cls, y = diag(3L)[cls + 1L, , drop = FALSE])
}

# Images 8x8x1: class 0 = bright left half, 1 = bright top half; noisy.
img_data <- function(n, seed = 3L) {
  set.seed(seed)
  x <- array(runif(n * 64L) * 0.3, c(n, 8L, 8L, 1L))
  cls <- rep_len(0:1, n)
  for (i in seq_len(n)) {
    if (cls[i] == 0L) x[i, , 1:4, 1] <- x[i, , 1:4, 1] + 0.7
    else              x[i, 1:4, , 1] <- x[i, 1:4, , 1] + 0.7
  }
  list(x = x, cls = cls, y = diag(2L)[cls + 1L, , drop = FALSE])
}

mlp <- function(device, seed = 1L) {
  set.seed(seed)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(16L, activation = "relu", input_shape = 4L) |>
    ggml_layer_dense(3L, activation = "softmax")
  ggml_compile(m, optimizer = "adam", loss = "categorical_crossentropy",
               backend = device)
}

cnn <- function(device, seed = 1L) {
  set.seed(seed)
  m <- ggml_model_sequential() |>
    ggml_layer_conv_2d(4L, 3L, activation = "relu", input_shape = c(8L, 8L, 1L)) |>
    ggml_layer_flatten() |>
    ggml_layer_dense(2L, activation = "softmax")
  ggml_compile(m, optimizer = "adam", loss = "categorical_crossentropy",
               backend = device)
}

D  <- tab_data(256L)
DI <- img_data(128L)

# ---- 1. augment ------------------------------------------------------------------

scenario("augment: functions", "-", {
  set.seed(10)
  x <- array(runif(2 * 6 * 6 * 3), c(2L, 6L, 6L, 3L))
  chk(identical(dim(ggml_augment_flip(x, p = 1)), dim(x)), "flip keeps shape")
  chk(isTRUE(all.equal(ggml_augment_flip(ggml_augment_flip(x, p = 1), p = 1), x)),
      "flip twice with p = 1 is identity")
  chk(isTRUE(all.equal(ggml_augment_flip(x, p = 0), x)), "flip with p = 0 is identity")
  chk(isTRUE(all.equal(x[, , 6:1, ], ggml_augment_flip(x, p = 1))),
      "horizontal flip reverses the W axis")
  r <- x
  for (k in 1:4) r <- ggml_augment_rotate(r, k = 1L)
  chk(isTRUE(all.equal(r, x)), "four quarter turns are identity")
  chk(isTRUE(all.equal(ggml_augment_crop(x, padding = 0L), x)), "crop with padding 0 is identity")
  chk(identical(dim(ggml_augment_crop(x, padding = 2L)), dim(x)), "crop keeps shape")
  aug <- ggml_augmenter(function(x) ggml_augment_crop(x, 2L), function(x) ggml_augment_flip(x))
  set.seed(5); a1 <- aug(x); set.seed(5); a2 <- aug(x)
  chk(identical(a1, a2), "augmenter is reproducible under set.seed")
  chk(!isTRUE(all.equal(a1, x)), "augmenter changes the images")
  chk(inherits(tryCatch(ggml_augment_flip(matrix(1, 2, 2)), error = identity), "error"),
      "non-4D input is refused")
})

for (dev in DEVICES) scenario("augment: fit CNN", dev, {
  aug <- ggml_augmenter(function(x) ggml_augment_crop(x, 1L))
  set.seed(7)
  m <- ggml_fit(cnn(dev), DI$x, DI$y, epochs = 15L, batch_size = 16L,
                verbose = 0L, augment = aug)
  tl <- m$history$train_loss
  chk(all(is.finite(tl)), "train loss finite")
  chk(tail(tl, 1) < tl[1], sprintf("loss decreases (%.3f -> %.3f)", tl[1], tail(tl, 1)))
  a <- acc(ggml_predict(m, DI$x, batch_size = 16L), DI$y)
  chk(a > 0.8, sprintf("accuracy > 0.8 (%.3f)", a))
  # augment must actually be applied: a constant augmenter destroys learning
  set.seed(7)
  m0 <- ggml_fit(cnn(dev), DI$x, DI$y, epochs = 3L, batch_size = 16L, verbose = 0L,
                 augment = function(x) x * 0)
  a0 <- acc(ggml_predict(m0, DI$x, batch_size = 16L), DI$y)
  chk(a0 < 0.75, sprintf("zeroing augmenter is applied (accuracy %.3f)", a0))
  chk(inherits(tryCatch(ggml_fit(mlp(dev), D$x, D$y, epochs = 1L, verbose = 0L,
                                 augment = aug), error = identity), "error"),
      "augment on a non-image model is refused")
})

# ---- 2. checkpoint / resume / cost tracker --------------------------------------

for (dev in DEVICES) scenario("checkpoint + resume", dev, {
  dir <- tempfile("ckpt"); dir.create(dir)
  on.exit(unlink(dir, recursive = TRUE))
  path <- file.path(dir, "ck_{epoch}.ggml")
  E <- 6L
  # uninterrupted run
  set.seed(11)
  m_full <- ggml_fit(mlp(dev), D$x, D$y, epochs = E, batch_size = 32L, verbose = 0L,
                     validation_split = 0.2,
                     callbacks = list(ggml_callback_model_checkpoint(path, verbose = FALSE)))
  files <- list.files(dir, pattern = "^ck_[0-9]+\\.ggml$")
  chk(length(files) == E, sprintf("one checkpoint per epoch (%d files)", length(files)))
  # interrupted at 3, resumed to E
  set.seed(11)
  m_a <- ggml_fit(mlp(dev), D$x, D$y, epochs = 3L, batch_size = 32L, verbose = 0L,
                  validation_split = 0.2,
                  callbacks = list(ggml_callback_model_checkpoint(path, verbose = FALSE)))
  set.seed(999)   # resume must restore the RNG itself
  m_r <- ggml_fit(mlp(dev), D$x, D$y, epochs = E, batch_size = 32L, verbose = 0L,
                  validation_split = 0.2,
                  callbacks = list(ggml_callback_model_checkpoint(path, verbose = FALSE)),
                  resume = file.path(dir, "ck_3.ggml"))
  p_full <- ggml_predict(m_full, D$x); p_r <- ggml_predict(m_r, D$x)
  d <- max(abs(p_full - p_r))
  tol <- if (dev == "cpu") 0 else 1e-4
  chk(d <= tol, sprintf("resumed run == uninterrupted run (max diff %.2e, tol %.0e)", d, tol))
  chk(length(m_r$history$train_loss) == E, "history covers all epochs after resume")
  chk(isTRUE(all.equal(m_r$history$train_loss[1:3], m_full$history$train_loss[1:3])),
      "restored history matches the first epochs")
  ck <- ggml_unserialize_model(readBin(file.path(dir, "ck_3.ggml"), "raw",
                                       file.size(file.path(dir, "ck_3.ggml"))),
                               backend = dev)
  chk(isTRUE(all.equal(ggml_predict(ck, D$x), ggml_predict(m_a, D$x), tolerance = 1e-5)),
      "checkpoint at epoch 3 predicts like the model after 3 epochs")
  # save_best_only
  dir2 <- file.path(dir, "best"); dir.create(dir2)
  set.seed(11)
  ggml_fit(mlp(dev), D$x, D$y, epochs = 4L, batch_size = 32L, verbose = 0L,
           validation_split = 0.2,
           callbacks = list(ggml_callback_model_checkpoint(file.path(dir2, "best.ggml"),
                                                           save_best_only = TRUE,
                                                           verbose = FALSE)))
  chk(file.exists(file.path(dir2, "best.ggml")), "save_best_only writes the file")
})

for (dev in DEVICES) scenario("cost tracker", dev, {
  ct <- ggml_callback_cost_tracker(verbose = FALSE)
  ggml_fit(mlp(dev), D$x, D$y, epochs = 3L, batch_size = 32L, verbose = 0L,
           validation_split = 0.25, callbacks = list(ct))
  h <- ct$history(); s <- ct$summary()
  chk(nrow(h) == 3L, sprintf("history has one row per epoch (%d)", nrow(h)))
  chk(all(h$epoch_sec > 0), "epoch_sec > 0")
  chk(all(h$train_batches > 0) && all(h$val_batches > 0), "train and val batches counted")
  chk(all(h$batch_ms_max >= h$batch_ms_mean), "batch max >= mean")
  chk(s$epochs == 3L && s$total_sec > 0, "summary epochs and total time")
  chk(s$n_params == 4 * 16 + 16 + 16 * 3 + 3, sprintf("n_params = 131 (%s)", s$n_params))
})

# ---- 3. losses (low-level optimizer API) ------------------------------------------

loss_run <- function(dev, loss_type, labels, x, loss_ext = NULL, epochs = 150L) {
  set.seed(1)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(16L, activation = "relu") |>
    ggml_layer_dense(3L)                       # logits: the loss applies softmax
  m$input_shape <- 4L
  m <- ggml_compile(m, optimizer = "adam", loss = "mse", backend = dev)
  gi <- ggmlR:::nn_build_graph(m, 32L, training = TRUE)
  on.exit({
    ggml_free(gi$ctx_compute)
    ggml_backend_sched_free(m$compilation$sched)
    ggml_backend_free(m$compilation$backend)
    if (!is.null(m$compilation$cpu_backend)) ggml_backend_free(m$compilation$cpu_backend)
  })
  ctx <- ggml_opt_init_for_fit(m$compilation$sched, loss_type, ggml_opt_optimizer_type_adamw(),
                               1L, gi$ctx_compute, gi$inputs, gi$outputs, loss_ext = loss_ext)
  on.exit(ggml_opt_free(ctx$opt_ctx), add = TRUE, after = FALSE)
  n  <- nrow(x)
  ds <- ggml_opt_dataset_init(GGML_TYPE_F32, GGML_TYPE_F32, 4, nrow(labels), n, 1)
  on.exit(ggml_opt_dataset_free(ds), add = TRUE, after = FALSE)
  ggml_backend_tensor_set_data(ggml_opt_dataset_data(ds), as.numeric(t(x)))
  ggml_backend_tensor_set_data(ggml_opt_dataset_labels(ds), as.numeric(labels))
  losses <- numeric(epochs)
  for (e in seq_len(epochs)) {
    rt <- ggml_opt_result_init()
    ggml_opt_epoch(ctx$opt_ctx, ds, rt, NULL, idata_split = n,
                   callback_train = FALSE, callback_eval = FALSE)
    losses[e] <- ggml_opt_result_loss(rt)[1]
    ggml_opt_result_free(rt)
  }
  re <- ggml_opt_result_init(); on.exit(ggml_opt_result_free(re), add = TRUE, after = FALSE)
  ggml_opt_epoch(ctx$opt_ctx, ds, NULL, re, idata_split = 0,
                 callback_train = FALSE, callback_eval = FALSE)
  list(losses = losses, eval_loss = ggml_opt_result_loss(re)[1],
       eval_acc = ggml_opt_result_accuracy(re)[1])
}

for (dev in DEVICES) scenario("losses: sparse / smoothing / focal / custom", dev, {
  CE  <- ggml_opt_loss_type_cross_entropy()
  SCE <- ggml_opt_loss_type_sparse_cross_entropy()
  oh  <- t(D$y)                 # C x n one-hot
  sp  <- matrix(D$cls, 1L)      # 1 x n class index
  base <- loss_run(dev, CE, oh, D$x)
  chk(all(is.finite(base$losses)) && tail(base$losses, 1) < base$losses[1],
      sprintf("CE trains (%.3f -> %.3f)", base$losses[1], tail(base$losses, 1)))
  chk(base$eval_acc > 0.7, sprintf("CE accuracy > 0.7 (%.3f)", base$eval_acc))
  s <- loss_run(dev, SCE, sp, D$x)
  chk(abs(s$eval_loss - base$eval_loss) < 1e-4,
      sprintf("sparse == dense loss (%.6f vs %.6f)", s$eval_loss, base$eval_loss))
  chk(s$eval_acc == base$eval_acc, "sparse == dense accuracy")
  ls <- loss_run(dev, CE, oh, D$x, loss_ext = list(label_smoothing = 0.2))
  chk(ls$eval_loss > base$eval_loss,
      sprintf("label smoothing raises the loss floor (%.3f > %.3f)", ls$eval_loss, base$eval_loss))
  chk(ls$eval_acc > 0.7, sprintf("label smoothing still learns (%.3f)", ls$eval_acc))
  f0 <- loss_run(dev, CE, oh, D$x, loss_ext = list(focal_gamma = 0))
  chk(abs(f0$eval_loss - base$eval_loss) < 1e-4, "focal gamma = 0 equals plain CE")
  f2 <- loss_run(dev, CE, oh, D$x, loss_ext = list(focal_gamma = 2, focal_alpha = list(c(1, 1, 1))))
  chk(f2$eval_loss < base$eval_loss, "focal gamma = 2 down-weights easy samples (lower loss)")
  chk(f2$eval_acc > 0.7, sprintf("focal still learns (%.3f)", f2$eval_acc))
  custom_ce <- function(ctx, y_pred, y_true, head) {
    # mean squared error on softmax(logits), different from CE but trainable
    p <- ggml_soft_max(ctx, y_pred)
    ggml_scale(ctx, ggml_sum(ctx, ggml_sqr(ctx, ggml_sub(ctx, p, y_true))), 1 / ggml_nelements(y_pred))
  }
  cu <- loss_run(dev, ggml_opt_loss_type_custom(), oh, D$x,
                 loss_ext = list(custom_fns = list(custom_ce)))
  chk(all(is.finite(cu$losses)) && tail(cu$losses, 1) < cu$losses[1],
      sprintf("custom loss trains (%.4f -> %.4f)", cu$losses[1], tail(cu$losses, 1)))
})

# ---- 4. serialization --------------------------------------------------------------

for (dev in DEVICES) scenario("serialize / bundle / save-load", dev, {
  set.seed(3)
  m <- ggml_fit(mlp(dev), D$x, D$y, epochs = 5L, batch_size = 32L, verbose = 0L)
  p <- ggml_predict(m, D$x)
  raw <- ggml_serialize_model(m)
  chk(is.raw(raw) && length(raw) > 0, sprintf("serialize gives raw bytes (%d)", length(raw)))
  m2 <- ggml_unserialize_model(raw, backend = dev)
  chk(identical(ggml_predict(m2, D$x), p), "unserialized model predicts bit for bit")
  other <- if (dev == "cpu") (if (HAS_VK) "vulkan" else NULL) else "cpu"
  if (!is.null(other)) {
    m3 <- ggml_unserialize_model(raw, backend = other)
    chk(max(abs(ggml_predict(m3, D$x) - p)) < 1e-3, sprintf("loads and predicts on %s", other))
  }
  bad <- raw; i <- length(bad) %/% 2L; bad[i] <- as.raw(bitwXor(as.integer(bad[i]), 1L))
  chk(inherits(tryCatch(ggml_unserialize_model(bad), error = identity), "error"),
      "a flipped byte is detected")
  chk(inherits(tryCatch(ggml_unserialize_model(raw[1:100]), error = identity), "error"),
      "truncated bytes are refused")
  # training continues after unserialize
  m4 <- ggml_fit(ggml_unserialize_model(raw, backend = dev), D$x, D$y, epochs = 1L,
                 batch_size = 32L, verbose = 0L)
  chk(all(is.finite(m4$history$train_loss)), "unserialized model trains further")
  f <- tempfile(fileext = ".rds"); on.exit(unlink(f))
  ggml_save_model(m, f)
  chk(identical(ggml_predict(ggml_load_model(f, backend = dev), D$x), p),
      "save_model / load_model bit for bit")
  if (requireNamespace("bundle", quietly = TRUE)) {
    b <- bundle::bundle(m)
    chk(inherits(b, "bundle"), "bundle::bundle works")
    rt <- unserialize(serialize(b, NULL))           # as if sent to another process
    old <- options(ggmlR.bundle_backend = dev)
    mb <- bundle::unbundle(rt)
    options(old)
    chk(identical(ggml_predict(mb, D$x), p), "unbundled on the same device: bit for bit")
    ma <- bundle::unbundle(rt)                      # default "auto" backend
    da <- max(abs(ggml_predict(ma, D$x) - p))
    chk(da < 1e-3, sprintf("unbundled with backend auto: close (max diff %.2e)", da))
  } else chk(TRUE, "bundle not installed (skipped)")
})

# ---- 5. quantize_auto ----------------------------------------------------------------

for (dev in DEVICES) scenario("quantize_auto", dev, {
  set.seed(4)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(64L, activation = "relu", input_shape = 4L) |>
    ggml_layer_dense(64L, activation = "relu") |>
    ggml_layer_dense(3L, activation = "softmax")
  m <- ggml_compile(m, optimizer = "adam", loss = "categorical_crossentropy", backend = dev)
  m <- ggml_fit(m, D$x, D$y, epochs = 20L, batch_size = 32L, verbose = 0L)
  a32 <- acc(ggml_predict(m, D$x), D$y)
  q <- ggml_quantize_auto(m, D$x, D$y, tolerance = 0.05, search = "all")
  chk(is.list(q) && all(c("model", "type", "baseline", "table") %in% names(q)), "result fields")
  chk(q$type %in% c("f32", "q4_0", "q8_0", "f16"), sprintf("chosen type: %s", q$type))
  chk(nrow(q$table) == 4L && q$table$type[1] == "f32", "table: baseline + 3 types")
  chk(all(q$table$size_ratio[-1] < 1), "quantized sizes are smaller than f32")
  chk(isTRUE(q$table$passed[q$table$type == "f16"]), "f16 passes a 5% tolerance")
  aq <- acc(ggml_predict(q[["model"]], D$x), D$y)
  chk(abs(aq - a32) < 0.05, sprintf("chosen model accuracy close to f32 (%.3f vs %.3f)", aq, a32))
  qs <- ggml_quantize_auto(m, D$x, D$y, tolerance = 1e9, search = "first")
  chk(qs$type == "q4_0", sprintf("search = first with a huge tolerance picks q4_0 (%s)", qs$type))
  print(q$table)
})

# ---- 6. deploy handlers ----------------------------------------------------------------

fake_res <- function() {
  r <- new.env(); r$status <- 200L; r$body <- NULL; r$headers <- list()
  r$setHeader <- function(k, v) r$headers[[k]] <- v
  r
}

dev1 <- DEVICES[1]
set.seed(5)
M_DEPLOY <- ggml_fit(mlp(dev1), D$x, D$y, epochs = 5L, batch_size = 32L, verbose = 0L)
P_DEPLOY <- ggml_predict(M_DEPLOY, D$x[1:5, , drop = FALSE])

if (all(vapply(c("vetiver", "bundle", "tibble"), requireNamespace, logical(1), quietly = TRUE))) {
  scenario("deploy: vetiver handler", dev1, {
    df <- as.data.frame(D$x); names(df) <- paste0("x", 1:4)
    v <- ggml_vetiver_model(M_DEPLOY, "mlp", class_levels = c("a", "b", "c"),
                            prototype_data = df[0, ])
    chk(inherits(v, "vetiver_model"), "vetiver_model object")
    chk(inherits(v$model, "bundle"), "model is stored as a bundle")
    # vetiver_api() unbundles before it builds the handler; do the same
    v$model <- bundle::unbundle(v$model)
    h <- vetiver::handler_predict(v)
    res <- fake_res()
    out <- h(list(body = df[1:5, ]), res)
    body <- if (!is.null(res$body)) jsonlite::fromJSON(res$body) else out
    chk(res$status == 200L, sprintf("status 200 (%s)", res$status))
    chk(!is.null(body), "response has a body")
    str(body)
    res2 <- fake_res()
    h(list(body = NULL), res2)
    chk(res2$status == 400L, "empty body -> 400")
    res3 <- fake_res()
    h(list(body = list(1, 2)), res3)
    chk(res3$status == 400L, "non data-frame body -> 400")
  })
} else skip_scenario("deploy: vetiver handler", dev1, "vetiver/bundle/tibble not installed")

if (all(vapply(c("plumber", "jsonlite"), requireNamespace, logical(1), quietly = TRUE))) {
  scenario("deploy: plumber handler", dev1, {
    api <- ggml_plumber_api(M_DEPLOY, backend = dev1, max_rows = 10L)
    chk(inherits(api, "Plumber"), "Plumber router")
    eps <- unlist(lapply(api$endpoints, function(g) g), recursive = FALSE)
    ep  <- Filter(function(e) identical(e$path, "/predict"), eps)
    chk(length(ep) == 1L, "/predict endpoint registered")
    f <- ep[[1]]$getFunc()
    call <- function(json) {
      res <- fake_res()
      out <- f(list(bodyRaw = charToRaw(json)), res)
      list(status = res$status, out = out)
    }
    r <- call(jsonlite::toJSON(list(x = D$x[1:5, ]), digits = NA))
    chk(r$status == 200L, sprintf("valid request -> 200 (%s)", r$status))
    pr <- matrix(unlist(r$out$pred), nrow = 5L)
    chk(length(pr) == length(P_DEPLOY) && max(abs(pr - P_DEPLOY)) < 1e-5,
        "predictions match ggml_predict")
    chk(call("{not json")$status == 400L, "invalid JSON -> 400")
    chk(call("")$status == 400L, "empty body -> 400")
    chk(call(jsonlite::toJSON(list(x = D$x[1:11, ]), digits = NA))$status != 200L,
        "more than max_rows rows refused")
    chk(call(jsonlite::toJSON(list(x = D$x[1:2, 1:3]), digits = NA))$status == 400L,
        "wrong number of features -> 400")
  })
} else skip_scenario("deploy: plumber handler", dev1, "plumber/jsonlite not installed")

# ---- 7. functional generator ----------------------------------------------------------

for (dev in DEVICES) scenario("functional generator", dev, {
  BS <- 32L
  make_gen <- function(x, y) {
    i <- 0L; n <- nrow(x) %/% BS
    function() {
      if (i >= n) { i <<- 0L; return(NULL) }
      idx <- i * BS + seq_len(BS); i <<- i + 1L
      list(x[idx, , drop = FALSE], y[idx, , drop = FALSE])
    }
  }
  set.seed(6)
  inp <- ggml_input(shape = 4L)
  out <- inp |> ggml_layer_dense(16L, activation = "relu") |>
    ggml_layer_dense(3L, activation = "softmax")
  m <- ggml_compile(ggml_model(inputs = inp, outputs = out), optimizer = "adam",
                    loss = "categorical_crossentropy", backend = dev)
  m <- ggml_fit(m, generator = make_gen(D$x, D$y), epochs = 100L, batch_size = BS,
                verbose = 0L)
  tl <- m$history$train_loss
  chk(length(tl) == 100L && all(is.finite(tl)), "100 finite epoch losses")
  chk(tail(tl, 1) < tl[1], sprintf("loss decreases (%.3f -> %.3f)", tl[1], tail(tl, 1)))
  a <- acc(ggml_predict(m, D$x), D$y)
  chk(a > 0.7, sprintf("accuracy > 0.7 (%.3f)", a))
  # generator == in-memory x/y without shuffle: same batches, same result
  set.seed(6)
  inp2 <- ggml_input(shape = 4L)
  out2 <- inp2 |> ggml_layer_dense(16L, activation = "relu") |>
    ggml_layer_dense(3L, activation = "softmax")
  m2 <- ggml_compile(ggml_model(inputs = inp2, outputs = out2), optimizer = "adam",
                     loss = "categorical_crossentropy", backend = dev)
  m2 <- ggml_fit(m2, D$x, D$y, epochs = 100L, batch_size = BS, shuffle = FALSE, verbose = 0L)
  d <- max(abs(ggml_predict(m2, D$x) - ggml_predict(m, D$x)))
  chk(d < 1e-4, sprintf("generator == in-memory without shuffle (max diff %.2e)", d))
  # multi-input generator
  set.seed(6)
  ia <- ggml_input(shape = 2L, name = "a"); ib <- ggml_input(shape = 2L, name = "b")
  mo <- ggml_layer_concatenate(list(ia, ib), axis = 0L) |>
    ggml_layer_dense(16L, activation = "relu") |> ggml_layer_dense(3L, activation = "softmax")
  mm <- ggml_compile(ggml_model(inputs = list(ia, ib), outputs = mo), optimizer = "adam",
                     loss = "categorical_crossentropy", backend = dev)
  j <- 0L; nb <- nrow(D$x) %/% BS
  gen2 <- function() {
    if (j >= nb) { j <<- 0L; return(NULL) }
    idx <- j * BS + seq_len(BS); j <<- j + 1L
    list(inputs = list(D$x[idx, 1:2, drop = FALSE], D$x[idx, 3:4, drop = FALSE]),
         labels = list(D$y[idx, , drop = FALSE]))
  }
  mm <- ggml_fit(mm, generator = gen2, epochs = 100L, batch_size = BS, verbose = 0L)
  am <- acc(ggml_predict(mm, list(D$x[, 1:2], D$x[, 3:4])), D$y)
  chk(am > 0.7, sprintf("multi-input generator learns (%.3f)", am))
  bad <- function() list(D$x[1:5, ], D$y[1:5, ])
  chk(inherits(tryCatch(ggml_fit(m, generator = bad, epochs = 1L, batch_size = BS,
                                 verbose = 0L), error = identity), "error"),
      "a batch of the wrong size is refused")
})

# ---- summary --------------------------------------------------------------------------

res <- do.call(rbind, RESULTS)
cat("\n================ SUMMARY ================\n")
print(res, row.names = FALSE, right = FALSE)
cat(sprintf("\nscenarios: %d OK, %d FAIL, %d ERROR, %d SKIP;  checks: %d / %d passed\n",
            sum(res$status == "OK"), sum(res$status == "FAIL"), sum(res$status == "ERROR"),
            sum(res$status == "SKIP"), sum(res$passed), sum(res$total)))
