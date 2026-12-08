# ggml-opt loss extensions (ggmlR): SPARSE_CROSS_ENTROPY, label smoothing,
# focal gamma / alpha per head, CUSTOM loss via a builder callback.
#
# Routing is decided in one place (ce_route() in ggml-opt.cpp):
#   CE, all defaults      -> CROSS_ENTROPY_LOSS on the labels (graph unchanged)
#   CE, only eps > 0      -> CROSS_ENTROPY_LOSS on scale_bias(labels)
#   gamma > 0, alpha, or SPARSE -> CROSS_ENTROPY_LOSS_EXT

le_cleanup <- function(model) {
  ggml_backend_sched_free(model$compilation$sched)
  ggml_backend_free(model$compilation$backend)
  if (!is.null(model$compilation$cpu_backend)) {
    ggml_backend_free(model$compilation$cpu_backend)
  }
}

# Logits model: no activation on the last layer. The compile loss only picks
# the scheduler; ggml_opt_init_for_fit sets the real loss.
le_model <- function(n_out = 3L, depth = 1L, width = 8L, seed = 1L) {
  set.seed(seed)
  m <- ggml_model_sequential()
  for (k in seq_len(depth)) m <- ggml_layer_dense(m, width, activation = "relu")
  m <- ggml_layer_dense(m, n_out)
  m$input_shape <- 4L
  ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
}

le_data <- function(n, C = 3L, seed = 2L) {
  set.seed(seed)
  x <- matrix(runif(n * 4), n, 4)
  y <- as.integer((x[, 1] + 2 * x[, 2] + x[, 3]) * C / 4) %% C   # 0-based class
  list(x = x, y = y, onehot = t(diag(C)[y + 1L, , drop = FALSE]))  # C x n
}

# Train on the first n_train rows for one epoch (validation on the rest), then
# evaluate everything once more. labels: ne_label x n matrix.
le_run <- function(loss_type, labels, x, batch = 16L, n_train = nrow(x),
                   opt_period = 1L, loss_ext = NULL, n_out = 3L, depth = 1L,
                   after_init = NULL, train = TRUE) {
  ggml_set_n_threads(2L)
  m  <- le_model(n_out = n_out, depth = depth)
  gi <- ggmlR:::nn_build_graph(m, batch, training = TRUE)
  on.exit({ ggml_free(gi$ctx_compute); le_cleanup(m) }, add = TRUE)
  n_model <- ggml_graph_n_nodes(ggml_build_forward_expand(gi$ctx_compute, gi$outputs))

  ctx <- ggml_opt_init_for_fit(m$compilation$sched, loss_type,
                               ggml_opt_optimizer_type_adamw(), opt_period,
                               gi$ctx_compute, gi$inputs, gi$outputs,
                               loss_ext = loss_ext)
  on.exit(ggml_opt_free(ctx$opt_ctx), add = TRUE, after = FALSE)
  if (!is.null(after_init)) after_init(ctx$opt_ctx)

  n  <- nrow(x)
  ds <- ggml_opt_dataset_init(GGML_TYPE_F32, GGML_TYPE_F32, 4, nrow(labels), n, 1)
  on.exit(ggml_opt_dataset_free(ds), add = TRUE, after = FALSE)
  ggml_backend_tensor_set_data(ggml_opt_dataset_data(ds), as.numeric(t(x)))
  ggml_backend_tensor_set_data(ggml_opt_dataset_labels(ds), as.numeric(labels))

  rt <- ggml_opt_result_init(); re <- ggml_opt_result_init(); r2 <- ggml_opt_result_init()
  on.exit({ ggml_opt_result_free(rt); ggml_opt_result_free(re); ggml_opt_result_free(r2) },
          add = TRUE, after = FALSE)
  if (train) ggml_opt_epoch(ctx$opt_ctx, ds, rt, if (n_train < n) re else NULL,
                 idata_split = n_train, callback_train = FALSE, callback_eval = FALSE)
  # eval-only epoch: the last allocated graph is the forward graph gf
  ggml_opt_epoch(ctx$opt_ctx, ds, NULL, r2, idata_split = 0,
                 callback_train = FALSE, callback_eval = FALSE)

  opt <- ctx$opt_ctx
  list(train_loss = ggml_opt_result_loss(rt)[1],
       eval_loss  = ggml_opt_result_loss(r2)[1],
       eval_acc   = ggml_opt_result_accuracy(r2)[1],
       op         = ggml_op_desc(ggml_opt_loss(opt)),
       n_nodes    = .Call("R_ggml_opt_graph_n_nodes", opt),
       n_model    = n_model,
       # looked up now: opt_ctx is freed when this function returns
       has_nodes  = vapply(c("labels_smoothed", "labels_index"), function(nm)
                      !is.null(.Call("R_ggml_opt_graph_tensor", opt, nm)), logical(1)))
}

CE  <- function() ggml_opt_loss_type_cross_entropy()
SCE <- function() ggml_opt_loss_type_sparse_cross_entropy()

# ---- routing ------------------------------------------------------------------

test_that("routing: plain CE and smoothing keep the old op and graph; the rest use _EXT", {
  d <- le_data(64L)

  plain <- le_run(CE(), d$onehot, d$x)
  expect_identical(plain$op, "CROSS_ENTROPY_LOSS")
  expect_false(plain$has_nodes[["labels_smoothed"]])
  expect_false(plain$has_nodes[["labels_index"]])
  # gf = model + loss + pred + argmax(labels) + count_equal: the pre-change
  # structure, node for node.
  expect_identical(plain$n_nodes, plain$n_model + 4L)

  # all-zero parameters are the defaults: same graph
  zero <- le_run(CE(), d$onehot, d$x,
                 loss_ext = list(label_smoothing = 0, focal_gamma = 0))
  expect_identical(zero$n_nodes, plain$n_nodes)
  expect_equal(zero$eval_loss, plain$eval_loss, tolerance = 1e-7)

  sm <- le_run(CE(), d$onehot, d$x, loss_ext = list(label_smoothing = 0.1))
  expect_identical(sm$op, "CROSS_ENTROPY_LOSS")
  expect_true(sm$has_nodes[["labels_smoothed"]])
  expect_identical(sm$n_nodes, plain$n_nodes + 1L)      # + scale_bias only

  fo <- le_run(CE(), d$onehot, d$x, loss_ext = list(focal_gamma = 2))
  expect_identical(fo$op, "CROSS_ENTROPY_LOSS_EXT")

  al <- le_run(CE(), d$onehot, d$x, loss_ext = list(focal_alpha = list(c(1, 2, 3))))
  expect_identical(al$op, "CROSS_ENTROPY_LOSS_EXT")     # alpha with gamma = 0

  sp <- le_run(SCE(), matrix(d$y, 1L), d$x)
  expect_identical(sp$op, "CROSS_ENTROPY_LOSS_EXT")
  expect_true(sp$has_nodes[["labels_index"]])
})

# ---- sparse == dense, including accuracy ----------------------------------------

test_that("sparse labels train and score exactly like dense one-hot", {
  d <- le_data(96L)
  for (ext in list(NULL,
                   list(label_smoothing = 0.1),
                   list(focal_gamma = 2, focal_alpha = list(c(0.5, 1, 2))))) {
    # dense through the same op as sparse when any parameter is set, the old
    # op otherwise -- both must agree with the sparse head.
    de <- le_run(CE(),  d$onehot,        d$x, n_train = 64L, loss_ext = ext)
    sp <- le_run(SCE(), matrix(d$y, 1L), d$x, n_train = 64L, loss_ext = ext)
    info <- paste(deparse(ext), collapse = "")
    expect_equal(sp$train_loss, de$train_loss, tolerance = 1e-5, info = info)
    expect_equal(sp$eval_loss,  de$eval_loss,  tolerance = 1e-5, info = info)
    expect_equal(sp$eval_acc,   de$eval_acc,   info = info)
    expect_true(sp$eval_acc > 0 && sp$eval_acc <= 1, info = info)
  }
})

test_that("sparse accuracy counts an out-of-range label as wrong, never as right", {
  # The R API rejects such labels before they reach the dataset; this pins
  # what the C side does if a direct caller passes one anyway.
  # No training: both runs score the same initial weights.
  d <- le_data(32L)
  good <- le_run(SCE(), matrix(d$y, 1L), d$x, train = FALSE)
  y_bad <- d$y; y_bad[1:4] <- c(-1, 3, 7, 1e6)
  bad <- le_run(SCE(), matrix(y_bad, 1L), d$x, train = FALSE)
  expect_true(is.finite(bad$eval_loss))
  expect_lte(bad$eval_acc, good$eval_acc + 1e-12)
  expect_gte(bad$eval_acc, good$eval_acc - 4 / 32 - 1e-12)   # only those 4 rows can change
})

# ---- alpha upload -----------------------------------------------------------------

test_that("alpha is uploaded: scaling alpha scales the loss (opt_period, reset)", {
  # One training batch (16 of 32 rows): its loss is computed before any
  # optimizer step, so with the same initial weights it is exactly linear in
  # alpha. Every R entry point builds with GGML_OPT_BUILD_TYPE_OPT; the
  # FORWARD/GRAD allocation paths share ggml_opt_alloc_static() with it.
  d <- le_data(32L)
  ev <- function(alpha, opt_period = 1L, reset = FALSE)
    le_run(CE(), d$onehot, d$x, n_train = 16L, opt_period = opt_period,
           loss_ext = list(focal_gamma = 1, focal_alpha = list(alpha)),
           after_init = if (reset) function(o) ggml_opt_reset(o, optimizer = TRUE))
  for (p in c(1L, 2L)) for (reset in c(FALSE, TRUE)) {
    a1 <- ev(c(1, 1, 1), p, reset)
    a2 <- ev(c(2, 2, 2), p, reset)
    info <- sprintf("opt_period=%d reset=%s", p, reset)
    expect_gt(a1$train_loss, 0, label = info)          # not an unfilled (zero) alpha
    expect_equal(a2$train_loss, 2 * a1$train_loss, tolerance = 1e-5, info = info)
  }
  # alpha of ones through _EXT == the old op
  ones <- le_run(CE(), d$onehot, d$x, loss_ext = list(focal_alpha = list(c(1, 1, 1))))
  base <- le_run(CE(), d$onehot, d$x)
  expect_equal(ones$eval_loss, base$eval_loss, tolerance = 1e-5)
})

# ---- custom loss --------------------------------------------------------------------

custom_mse <- function(ctx, y_pred, y_true, head) {
  n <- ggml_nelements(y_pred)
  ggml_scale(ctx, ggml_sum(ctx, ggml_sqr(ctx, ggml_sub(ctx, y_pred, y_true))), 1 / n)
}

test_that("a custom loss matches the built-in loss it re-implements", {
  d <- le_data(64L)
  y <- t(cbind(d$x[, 1] + d$x[, 2], d$x[, 3], d$x[, 4] - d$x[, 1]))   # 3 x n targets
  b <- le_run(ggml_opt_loss_type_mse(), y, d$x, n_train = 48L)
  c <- le_run(ggml_opt_loss_type_custom(), y, d$x, n_train = 48L,
              loss_ext = list(custom_fns = list(custom_mse)))
  expect_equal(c$train_loss, b$train_loss, tolerance = 1e-6)
  expect_equal(c$eval_loss,  b$eval_loss,  tolerance = 1e-6)
  expect_true(is.na(c$eval_acc))                     # no accuracy for custom heads
})

test_that("opt_period: batch 16 x period 1 and batch 8 x period 2 give the same update", {
  d <- le_data(16L)
  for (lt in list(list(type = CE(), lab = d$onehot, ext = NULL),
                  list(type = SCE(), lab = matrix(d$y, 1L), ext = list(focal_gamma = 2)),
                  list(type = ggml_opt_loss_type_custom(), lab = d$onehot,
                       ext = list(custom_fns = list(custom_mse))))) {
    a <- le_run(lt$type, lt$lab, d$x, batch = 16L, opt_period = 1L, loss_ext = lt$ext)
    b <- le_run(lt$type, lt$lab, d$x, batch = 8L,  opt_period = 2L, loss_ext = lt$ext)
    expect_equal(b$eval_loss, a$eval_loss, tolerance = 1e-5)
  }
})

test_that("custom loss errors are R errors at init, with a clear message", {
  d <- le_data(16L)
  y <- d$onehot
  run <- function(fn, ...) le_run(ggml_opt_loss_type_custom(), y, d$x,
                                  loss_ext = list(custom_fns = list(fn), ...))
  # R error inside the function
  expect_error(run(function(ctx, p, t, h) stop("boom")), "head 1.*boom")
  # not a tensor
  expect_error(run(function(ctx, p, t, h) 1), "must return a ggml tensor")
  # not a scalar
  expect_error(run(function(ctx, p, t, h) ggml_sub(ctx, p, t)), "scalar F32")
  # a constant leaf in the buffer-less context
  expect_error(run(function(ctx, p, t, h)
                 ggml_add(ctx, ggml_sum(ctx, p), ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1L))),
               "constant")
  # more tensors than the budget: the context overflow is caught, not fatal
  many <- function(ctx, p, t, h) {
    s <- ggml_sum(ctx, ggml_sub(ctx, p, t))
    for (k in 1:20) s <- ggml_scale(ctx, s, 1)
    s
  }
  expect_error(run(many, custom_max_nodes = 4), "custom_max_nodes")
  expect_no_error(run(many, custom_max_nodes = 64))
  # session still usable after all of the above
  expect_no_error(run(custom_mse))
})

test_that("a graph whose forward pass fits but whose backward pass does not is an R error", {
  # Deep model with the smallest custom budget: forward fits in the default
  # graph size, the backward expansion does not. ggml's own graph-size check
  # is an R error in this package; the session must survive. It must fire
  # inside ggml_opt_init (graphs are built there), before any training step.
  d <- le_data(16L)
  reached <- FALSE
  expect_error(le_run(ggml_opt_loss_type_custom(), d$onehot, d$x, depth = 300L, width = 2L,
                      after_init = function(o) reached <<- TRUE,
                      loss_ext = list(custom_fns = list(custom_mse), custom_max_nodes = 1)))
  expect_false(reached)          # the error came from inside init, before any step
  expect_no_error(le_run(ggml_opt_loss_type_custom(), d$onehot, d$x,
                       loss_ext = list(custom_fns = list(custom_mse))))
})

test_that("tensors handed to the custom function are invalid after init", {
  d <- le_data(16L)
  kept <- NULL
  keep <- function(ctx, p, t, h) { kept <<- ctx; custom_mse(ctx, p, t, h) }
  le_run(ggml_opt_loss_type_custom(), d$onehot, d$x,
         loss_ext = list(custom_fns = list(keep)))
  expect_error(ggml_new_tensor_1d(kept, GGML_TYPE_F32, 1L))
})

# ---- R-side validation -------------------------------------------------------------

test_that("loss_ext values are validated in R before the context exists", {
  ck <- ggmlR:::nn_check_loss_ext
  expect_null(ck(NULL, CE()))
  expect_null(ck(list(label_smoothing = 0, focal_gamma = 0), CE()))
  expect_error(ck(list(label_smoothing = 1), CE()), "\\[0, 1\\)")
  expect_error(ck(list(label_smoothing = -0.1), CE()))
  expect_error(ck(list(focal_gamma = -1), CE()), ">= 0")
  expect_error(ck(list(focal_gamma = Inf), CE()))
  expect_error(ck(list(focal_gamma = 1), ggml_opt_loss_type_mse()), "cross-entropy heads only")
  expect_error(ck(list(focal_alpha = list(c(1, NA))), CE()), "finite")
  expect_error(ck(list(focal_alpha = list(c(1, -1))), CE()), ">= 0")
  expect_error(ck(list(focal_alpha = list(1, 2)), CE()), "list with 1")
  expect_error(ck(list(bogus = 1), CE()), "unknown")
  expect_error(ck(list(), ggml_opt_loss_type_custom()), "custom_fns")
  expect_error(ck(list(custom_fns = list(custom_mse)), CE()), "does not use a custom loss")
  expect_error(ck(list(custom_max_nodes = 0), CE()), "positive")
  # alpha length vs the number of classes is checked in C, at init
  d <- le_data(16L)
  expect_error(le_run(CE(), d$onehot, d$x, loss_ext = list(focal_alpha = list(c(1, 2)))),
               "number of classes")
})

test_that("failed inits free what they created: no memory growth over many failures", {
  # Live heap bytes (glibc mallinfo2), not RSS: RSS also counts what the
  # allocator keeps after free -- a failed init allocates large blocks before
  # it fails, glibc retains them, and RSS grew 15-29 MB over 150 failures with
  # no leak at all (live bytes: exactly 0 per iteration). NA off glibc.
  live <- function() .Call("R_ggmlr_heap_live_bytes", PACKAGE = "ggmlR")
  skip_if(is.na(live()), "needs glibc mallinfo2")
  d <- le_data(16L)
  fail_once <- function(k) {
    ext <- switch(k %% 3L + 1L,
      list(focal_alpha = list(c(1, 2))),                              # C mismatch, soft
      list(custom_fns = list(function(ctx, p, t, h) ggml_sub(ctx, p, t))),  # not scalar, soft
      list(custom_fns = list(function(ctx, p, t, h) stop("boom"))))   # R error in builder
    type <- if (k %% 3L == 0L) CE() else ggml_opt_loss_type_custom()
    tryCatch(le_run(type, d$onehot, d$x, loss_ext = ext, train = FALSE),
             error = function(e) NULL)
  }
  # Control: the same harness (model, scheduler, compute context, all freed)
  # without any init. Every call is bracketed by a full gc(), so R garbage and
  # finalizers do not count; after warm-up both give 0 bytes per iteration.
  harness_once <- function() {
    m  <- le_model()
    gi <- ggmlR:::nn_build_graph(m, 16L, training = TRUE)
    ggml_free(gi$ctx_compute); le_cleanup(m)
  }
  grow <- function(f) {
    gc(full = TRUE); b <- live()
    f()
    gc(full = TRUE); live() - b
  }
  ggml_set_n_threads(2L)
  for (k in 1:15) { harness_once(); fail_once(k) }  # warm up one-time caches
  g_ctrl <- numeric(90L); g_fail <- numeric(90L)
  for (k in seq_len(90L)) {                         # 30 of each failure kind
    g_ctrl[k] <- grow(harness_once)
    g_fail[k] <- grow(function() fail_once(k))
  }
  # A leak shows up as growth in (nearly) every failed init, so the median
  # catches it; a one-off release of memory left over from earlier test files
  # (seen: -19.7 MB in a single control iteration of the full suite) lands in
  # one iteration and does not move the median. Leaking even one small struct
  # (~100 bytes) per failure lifts the median above zero; the opt contexts
  # themselves would be hundreds of KB.
  expect_lte(median(g_fail), 64,
             label = sprintf("median live heap growth per failed init (%.0f bytes; sums: failed %.0f, control %.0f)",
                             median(g_fail), sum(g_fail), sum(g_ctrl)))
})
