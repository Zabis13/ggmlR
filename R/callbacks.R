# Callbacks for ggml_fit() epoch loop
# Each callback factory returns a list with on_train_begin, on_epoch_begin
# and/or on_epoch_end; every hook is optional.
#
# on_train_begin(logs, state) runs once per ggml_fit(), before the first epoch,
# with the same `state` environment the epoch hooks get. Stateful callbacks
# (early stopping, reduce-on-plateau, cosine decay) reset there, so one
# callback object can be reused across fits -- resample() folds, tune_grid()
# candidates -- each starting from scratch, as in Keras.

# Run the on_train_begin hooks. Called by every epoch loop (ggml_fit_opt,
# ggml_fit_opt_multi, ggml_fit_opt_gen and the two loops in the functional
# ggml_fit) right after `state` is built; each ggml_fit() goes through exactly
# one loop, so the hook fires once per fit.
.ggml_cb_train_begin <- function(callbacks, state) {
  # The checkpoint callback collects every callback's state (get_state()).
  state$callbacks <- callbacks
  for (cb in callbacks) {
    if (is.function(cb$on_train_begin)) cb$on_train_begin(list(), state)
  }
  # ggml_fit(resume = ): after the callbacks have reset themselves.
  if (!is.null(state$resume)) .ggml_resume_apply(state$resume, callbacks, state)
  invisible(NULL)
}


# ---- Fit context: what callbacks may reach of the model being trained --------
#
# ggml_fit() (sequential, functional, both generator paths) pushes the model and
# its training graph before it enters an epoch loop; the loop then calls
# .ggml_cb_attach(state, opt_ctx, data_state), which gives `state`:
#   snapshot()         the current weights, copied to R (host memory)
#   restore(snap)      write a snapshot back; names and shapes must match
#   opt_state()        optimizer state as from ggml_trainer()$opt_state()
#   set_opt_state(s)
#   model()            the model with the live weights (for saving)
#   data_state(), set_data_state(s)
#                      the shuffle state of the data (RNG and permutation);
#                      NULL for a generator, whose order is its own
#   resume             the checkpoint being resumed (ggml_fit(resume = )), or NULL
# The exported low-level loops (ggml_fit_opt() & co.) called directly have no
# model: there these are NULL, and callbacks that need them say so.

.ggml_fit_ctx_push <- function(model, graph_info) {
  # A pending resume belongs to this fit only: taken here, so that a nested
  # build (calibration, a callback's own fit) never sees it.
  resume <- .ggmlr_state$fit_resume
  .ggmlr_state$fit_resume <- NULL
  .ggmlr_state$fit_ctx <- c(list(list(model = model, graph_info = graph_info,
                                      resume = resume)),
                            .ggmlr_state$fit_ctx)
  invisible(NULL)
}
.ggml_fit_ctx_pop <- function() {
  .ggmlr_state$fit_ctx <- .ggmlr_state$fit_ctx[-1L]
  invisible(NULL)
}

# The epoch a resumed fit continues after (0 for a fresh fit), and the epochs a
# loop of `n` epochs in total still has to run.
.ggml_fit_resume_epoch <- function() {
  ctx <- if (length(.ggmlr_state$fit_ctx)) .ggmlr_state$fit_ctx[[1L]]
  if (is.null(ctx$resume)) 0L else as.integer(ctx$resume$epoch)
}
.ggml_fit_epochs <- function(n) {
  off <- .ggml_fit_resume_epoch()
  seq.int(off + 1L, length.out = max(0L, as.integer(n) - off))
}

# Every weight tensor of the training graph, named "layer<i>/<weight>"
# (sequential) or "node<k>/<weight>" (functional, k-th weighted node). The
# names are positions, not layer names or node ids: those come from global
# counters and differ between two builds of the same architecture, which a
# resumed fit is. Batch-norm running statistics are included: a restored model
# must normalize as it did then.
.ggml_fit_weight_tensors <- function(graph_info) {
  out <- list()
  add <- function(prefix, w) {
    for (nm in names(w)) {
      t <- w[[nm]]
      if (identical(typeof(t), "externalptr"))
        out[[paste0(prefix, "/", nm)]] <<- t
    }
  }
  if (!is.null(graph_info[["layers_built"]])) {
    lb <- graph_info[["layers_built"]]
    for (i in seq_along(lb)) add(paste0("layer", i), lb[[i]]$weights)
  } else {
    nw <- graph_info[["node_weights"]]
    for (k in seq_along(nw)) add(paste0("node", k), nw[[k]])
  }
  out
}

.ggml_weights_snapshot <- function(tensors) {
  structure(list(values = lapply(tensors, ggml_backend_tensor_get_data),
                 shapes = lapply(tensors, function(t) as.integer(ggml_tensor_shape(t)))),
            class = "ggml_weights_snapshot")
}

# All checks first, then the writes: a mismatch leaves the weights untouched.
.ggml_weights_restore <- function(tensors, snap, what = "restore()") {
  if (!inherits(snap, "ggml_weights_snapshot"))
    stop(what, ": 'snap' must come from state$snapshot()", call. = FALSE)
  have <- names(tensors); got <- names(snap$values)
  if (!setequal(have, got)) {
    lst <- function(x) paste(utils::head(x, 5L), collapse = ", ")
    miss <- setdiff(have, got); extra <- setdiff(got, have)
    stop(what, ": the snapshot does not match this model's parameters",
         if (length(miss)) paste0("; missing: ", lst(miss)),
         if (length(extra)) paste0("; not in the model: ", lst(extra)), call. = FALSE)
  }
  for (nm in have) {
    want <- as.integer(ggml_tensor_shape(tensors[[nm]]))
    if (!identical(as.integer(snap$shapes[[nm]]), want) ||
        length(snap$values[[nm]]) != prod(want))
      stop(sprintf("%s: parameter '%s' has shape %s in the snapshot, %s in the model",
                   what, nm, paste(snap$shapes[[nm]], collapse = "x"),
                   paste(want, collapse = "x")), call. = FALSE)
  }
  for (nm in have) ggml_backend_tensor_set_data(tensors[[nm]], snap$values[[nm]])
  invisible(NULL)
}

.ggml_cb_attach <- function(state, opt_ctx, data_state = NULL) {
  ctx <- if (length(.ggmlr_state$fit_ctx)) .ggmlr_state$fit_ctx[[1L]]
  if (is.null(ctx)) {
    state$snapshot <- state$restore <- state$model <- NULL
    state$opt_state <- state$set_opt_state <- NULL
    state$data_state <- state$set_data_state <- state$resume <- NULL
    return(invisible(NULL))
  }
  tensors <- .ggml_fit_weight_tensors(ctx$graph_info)
  is_sgd <- identical(ctx$model$compilation$optimizer, "sgd")
  state$snapshot <- function() .ggml_weights_snapshot(tensors)
  state$restore  <- function(snap) .ggml_weights_restore(tensors, snap)
  state$opt_state <- function() .trainer_opt_state_get(opt_ctx, state$lr_ud, is_sgd)
  state$set_opt_state <- function(s)
    .trainer_opt_state_set(opt_ctx, state$lr_ud, s, is_sgd)
  state$model <- function() nn_store_trained_weights(ctx$model, ctx$graph_info)
  state$data_state     <- data_state$get
  state$set_data_state <- data_state$set
  state$resume <- ctx$resume
  invisible(NULL)
}

# Shuffle state of an opt dataset: the context's mt19937 (with its seeded
# flag) and the dataset's permutation, which every epoch shuffles further.
.ggml_dataset_state <- function(opt_ctx, dataset) {
  list(
    get = function() list(
      kind = "dataset",
      rng  = .Call("R_ggml_opt_rng_state_get", opt_ctx, PACKAGE = "ggmlR"),
      perm = .Call("R_ggml_opt_dataset_permutation", dataset, PACKAGE = "ggmlR")),
    set = function(s) {
      if (!identical(s$kind, "dataset"))
        stop("resume: the checkpoint's data state is not an in-memory dataset's ",
             "(was the first run fed differently?)", call. = FALSE)
      .Call("R_ggml_opt_dataset_set_permutation", dataset, as.numeric(s$perm),
            PACKAGE = "ggmlR")
      .Call("R_ggml_opt_rng_state_set", opt_ctx, s$rng$state, isTRUE(s$rng$seeded),
            PACKAGE = "ggmlR")
      invisible(NULL)
    })
}

# Put a checkpoint's state back: callbacks, optimizer, data order, R's RNG --
# the last, so nothing drawn while restoring shifts it. The weights went in
# before the graph was built (ggml_copy_weights() in .ggml_fit_resumed()).
.ggml_resume_apply <- function(ck, callbacks, state) {
  n <- length(callbacks)
  if (!identical(as.integer(ck$n_callbacks), n))
    stop(sprintf(paste0("resume: the checkpoint was written by a fit with %d ",
                        "callback(s), this one has %d; pass the same callbacks ",
                        "list"), as.integer(ck$n_callbacks), n), call. = FALSE)
  for (i in seq_len(n)) {
    st <- ck$callbacks[[i]]
    if (is.null(st)) next
    if (!is.function(callbacks[[i]]$set_state))
      stop(sprintf("resume: callback %d has saved state but no set_state(); ",
                   i), "pass the same callbacks list", call. = FALSE)
    callbacks[[i]]$set_state(st$state)
  }
  if (!is.null(ck$opt_state)) {
    os <- structure(ck$opt_state, class = "ggml_opt_state")
    # Parameter names come from layer names, which differ between two builds
    # of one architecture: match by position, the shapes checked.
    cur <- state$opt_state()
    if (length(os$params) != length(cur$params))
      stop(sprintf("resume: the checkpoint's optimizer has %d parameters, this model %d",
                   length(os$params), length(cur$params)), call. = FALSE)
    for (k in seq_along(cur$params))
      if (!identical(as.numeric(os$params[[k]]$ne), as.numeric(cur$params[[k]]$ne)))
        stop(sprintf("resume: optimizer parameter %d ('%s') has shape %s in the checkpoint, %s here",
                     k, names(cur$params)[k], paste(os$params[[k]]$ne, collapse = "x"),
                     paste(cur$params[[k]]$ne, collapse = "x")), call. = FALSE)
    names(os$params) <- names(cur$params)
    state$set_opt_state(os)
  } else {
    warning("resume: the checkpoint has no optimizer state (save_optimizer = FALSE); ",
            "the optimizer starts afresh, so the run will differ from an ",
            "uninterrupted one", call. = FALSE)
  }
  if (!is.null(ck$data)) {
    if (!is.function(state$set_data_state))
      stop("resume: the checkpoint holds the order of an in-memory dataset, but this ",
           "fit reads a generator; resume it the way it was started", call. = FALSE)
    state$set_data_state(ck$data)
  }
  if (!is.null(ck$r_seed)) assign(".Random.seed", ck$r_seed, envir = globalenv())
  invisible(NULL)
}

# Built-in callbacks with no state worth saving in a checkpoint.
.ggml_cb_stateless <- function(cb) structure(cb, ggml_stateless = TRUE)

# Run the after_epoch hooks: after every callback's on_epoch_end, and also in
# the epoch a callback stopped training (a stop skips the on_epoch_end of the
# callbacks after it, not this). The checkpoint callback writes here, so the
# states it saves already include this epoch's updates whatever the order of
# the callbacks list. Internal protocol; called by the same five loops.
.ggml_cb_after_epoch <- function(callbacks, epoch, logs, state) {
  for (cb in callbacks) {
    if (is.function(cb$after_epoch)) cb$after_epoch(epoch, logs, state)
  }
  invisible(NULL)
}

# Run the on_train_end hooks, once after the last epoch (also after a callback
# stopped training early). Called by the same five loops as
# .ggml_cb_train_begin().
.ggml_cb_train_end <- function(callbacks, state) {
  for (cb in callbacks) {
    if (is.function(cb$on_train_end)) cb$on_train_end(list(), state)
  }
  invisible(NULL)
}

# ----------------------------------------------------------------------------
# Per-batch statistics
#
# A callback that sets `batch_stats = TRUE` gets, in every on_epoch_end,
# state$batch_stats = list(train_ms, val_ms, device_mem_peak, n_mem_queries):
# the wall time of each batch in ms, the peak device memory (bytes) and how many
# device memory queries went into it (time-sampled on batches, always at the
# epoch's start and end; see the recorder in r_interface_opt.c). The timing is
# taken after the synchronizing graph compute (in C
# for ggml_opt_epoch, after ggml_opt_eval() in the R loops), so asynchronous
# GPU work is counted. Without such a callback nothing is recorded.
# ----------------------------------------------------------------------------

# Returns the recorder, or NULL when no callback asks for batch statistics.
# Also puts n_params (trainable elements reachable from the loss) and
# backend_name into `state`.
.ggml_cb_batch_setup <- function(callbacks, state, sched, opt_ctx) {
  wants <- any(vapply(callbacks, function(cb) isTRUE(cb$batch_stats), logical(1)))
  if (!wants) return(NULL)
  dev <- NULL
  state$backend_name <- NA_character_
  be <- tryCatch(ggml_backend_sched_get_backend(sched, 0L), error = function(e) NULL)
  if (!is.null(be)) {
    state$backend_name <- tryCatch(ggml_backend_name(be),
                                   error = function(e) NA_character_)
    d <- tryCatch(ggml_backend_get_device(be), error = function(e) NULL)
    # GGML_BACKEND_DEVICE_TYPE_CPU = 0: no device memory to sample there
    if (!is.null(d) && !identical(ggml_backend_dev_type(d), 0L)) dev <- d
  }
  state$n_params <- tryCatch(
    .Call("R_ggml_count_params", ggml_opt_loss(opt_ctx), PACKAGE = "ggmlR"),
    error = function(e) NA_real_)
  # Device memory queries are time-sampled (each costs ~100 us on RADV);
  # 0 queries on every batch. Not part of the callback API: an option.
  iv <- getOption("ggmlR.cost_tracker_mem_interval_ms", 50)
  .Call("R_ggml_batch_rec_new", dev, as.numeric(iv), PACKAGE = "ggmlR")
}

.ggml_cb_batch_reset <- function(rec) {
  if (!is.null(rec)) .Call("R_ggml_batch_rec_reset", rec, PACKAGE = "ggmlR")
  invisible(NULL)
}

# phase: 0 = train, 1 = validation. For the R-side loops; ggml_opt_epoch
# ticks in C.
.ggml_cb_batch_tick <- function(rec, phase) {
  if (!is.null(rec)) .Call("R_ggml_batch_rec_tick", rec, as.integer(phase),
                           PACKAGE = "ggmlR")
  invisible(NULL)
}

.ggml_cb_batch_collect <- function(rec, state) {
  state$batch_stats <- if (is.null(rec)) NULL else
    .Call("R_ggml_batch_rec_get", rec, PACKAGE = "ggmlR")
  invisible(NULL)
}

# Resident set size of this process in bytes from /proc/self/status ("VmRSS",
# or "VmHWM" for the process high-water mark). NA where /proc is missing
# (anything but Linux), with one warning per session.
.ggml_rss_bytes <- function(field = "VmRSS") {
  st <- "/proc/self/status"
  v <- if (file.exists(st)) {
    l <- tryCatch(readLines(st, warn = FALSE), error = function(e) character())
    grep(paste0("^", field, ":"), l, value = TRUE)
  } else character()
  if (!length(v)) {
    if (!isTRUE(.ggmlr_state$rss_na_warned)) {
      .ggmlr_state$rss_na_warned <- TRUE
      warning("ggml_callback_cost_tracker(): process memory (RSS) is read from ",
              "/proc and is only available on Linux; it is reported as NA here",
              call. = FALSE)
    }
    return(NA_real_)
  }
  as.numeric(gsub("[^0-9]", "", v[1L])) * 1024   # the field is in kB
}

# ============================================================================
# Cost tracker
# ============================================================================

#' Training cost tracker callback
#'
#' Records, for every epoch, the wall time, the time per training and
#' validation batch (mean and maximum), the peak device memory and the peak
#' process memory, plus the number of trainable parameters. With
#' \code{verbose = TRUE} a one-paragraph summary is printed when training ends.
#'
#' Batch times are measured after each batch's synchronized graph compute, so
#' asynchronous GPU work is included; a batch covers the whole training step
#' (data upload, forward, backward, optimizer update). The maximum next to the
#' mean makes outliers -- first-batch pipeline compilation, a stall -- visible.
#'
#' Memory figures are \strong{lower bounds} on the true peak:
#' \itemize{
#'   \item \code{device_mem_peak}: memory in use on the \emph{device} (total
#'     minus free) as the driver reports it -- on Vulkan through
#'     \code{VK_EXT_memory_budget} -- so it covers every process on the device
#'     and moves with them, not just this one. The query is expensive (around
#'     100 us on RADV), so it is sampled by time: at the start and end of every
#'     epoch, and between them at most once per 50 ms (option
#'     \code{ggmlR.cost_tracker_mem_interval_ms}; 0 queries after every
#'     batch). The peak is the maximum over those samples; anything between
#'     them is missed. \code{NA} on the CPU backend and on devices without
#'     usage reporting.
#'   \item \code{rss_peak}: the process resident set size sampled at the start
#'     and end of the epoch (Linux, from \code{/proc/self/status}; \code{NA}
#'     with a one-time warning elsewhere). The summary also gives the process
#'     high-water mark (\code{VmHWM}), which is a true peak but covers the
#'     whole R session, not just this fit.
#' }
#'
#' The per-batch cost is two clock reads plus the occasional memory query;
#' nothing is recorded when no callback asks for it. FLOPs are not reported:
#' a correct count across every layer type (attention, recurrent, SSM,
#' convolutions) is a project of its own, and a wrong one is worse than none.
#'
#' Works with \code{ggml_fit()} (sequential and functional),
#' \code{ggml_fit_generator()} and the low-level \code{ggml_fit_opt()}.
#' Callbacks run in list order and a callback that stops training (early
#' stopping) skips the ones after it for that epoch, so put the tracker first
#' to record the final epoch too.
#'
#' @param verbose Logical; print a summary when training ends.
#' @return A callback list. Besides the hooks it has two accessors:
#'   \code{$history()} returns a data frame with one row per epoch
#'   (\code{epoch}, \code{epoch_sec}, \code{train_batches},
#'   \code{batch_ms_mean}, \code{batch_ms_max}, \code{val_batches},
#'   \code{val_batch_ms_mean}, \code{val_batch_ms_max},
#'   \code{device_mem_peak}, \code{rss_peak}; memory in bytes), and
#'   \code{$summary()} a list with \code{n_params}, \code{backend},
#'   \code{epochs}, \code{total_sec}, \code{batch_ms_mean},
#'   \code{batch_ms_max}, \code{device_mem_peak}, \code{rss_peak} and
#'   \code{rss_hwm}. Both describe the most recent fit; the tracker resets at
#'   the start of every fit.
#' @export
#' @family callbacks
#' @examples
#' \donttest{
#' tracker <- ggml_callback_cost_tracker(verbose = FALSE)
#' model <- ggml_model_sequential() |>
#'   ggml_layer_dense(16L, activation = "relu", input_shape = 4L) |>
#'   ggml_layer_dense(1L)
#' model <- ggml_compile(model, optimizer = "adam", loss = "mse",
#'                       backend = "cpu")
#' x <- matrix(runif(256 * 4), 256, 4)
#' model <- ggml_fit(model, x, matrix(rowSums(x)), epochs = 2L,
#'                   batch_size = 32L, verbose = 0L, callbacks = list(tracker))
#' tracker$history()
#' tracker$summary()$n_params
#' }
ggml_callback_cost_tracker <- function(verbose = TRUE) {
  env <- new.env(parent = emptyenv())
  # The same microsecond clock as the batch times: proc.time() ticks in ms,
  # which rounds a short epoch to 0.
  now <- function() ggml_time_us() / 1e6
  empty_history <- function() {
    data.frame(epoch = integer(0), epoch_sec = numeric(0),
               train_batches = integer(0), batch_ms_mean = numeric(0),
               batch_ms_max = numeric(0), val_batches = integer(0),
               val_batch_ms_mean = numeric(0), val_batch_ms_max = numeric(0),
               device_mem_peak = numeric(0), rss_peak = numeric(0))
  }
  reset <- function() {
    env$rows      <- list()
    env$n_params  <- NA_real_
    env$backend   <- NA_character_
    env$t_train   <- NA_real_
    env$total_sec <- NA_real_
    env$rss_hwm   <- NA_real_
    env$ms_sum    <- 0
    env$ms_n      <- 0L
  }
  reset()
  stat <- function(v, f) if (length(v)) f(v) else NA_real_
  max_na <- function(...) {
    v <- c(...)
    if (all(is.na(v))) NA_real_ else max(v, na.rm = TRUE)
  }
  fmt_bytes <- function(b) {
    if (is.na(b)) return("NA")
    if (b >= 2^30) sprintf("%.2f GB", b / 2^30) else sprintf("%.1f MB", b / 2^20)
  }

  history <- function() {
    if (!length(env$rows)) return(empty_history())
    do.call(rbind, env$rows)
  }
  summary <- function() {
    h <- history()
    list(n_params        = env$n_params,
         backend         = env$backend,
         epochs          = nrow(h),
         total_sec       = env$total_sec,
         batch_ms_mean   = if (env$ms_n > 0L) env$ms_sum / env$ms_n else NA_real_,
         batch_ms_max    = max_na(h$batch_ms_max),
         device_mem_peak = max_na(h$device_mem_peak),
         rss_peak        = max_na(h$rss_peak),
         rss_hwm         = env$rss_hwm)
  }

  .ggml_cb_stateless(list(
    batch_stats = TRUE,

    on_train_begin = function(logs, state) {
      reset()
      ggml_time_init()   # ggml_time_us() needs it on Windows
      env$n_params <- state$n_params %||% NA_real_
      env$backend  <- state$backend_name %||% NA_character_
      env$t_train  <- now()
    },

    on_epoch_begin = function(epoch, logs, state) {
      env$t_epoch   <- now()
      env$rss_begin <- .ggml_rss_bytes()
    },

    on_epoch_end = function(epoch, logs, state) {
      bs <- state$batch_stats
      tr <- bs$train_ms %||% numeric(0)
      va <- bs$val_ms   %||% numeric(0)
      env$ms_sum <- env$ms_sum + sum(tr)
      env$ms_n   <- env$ms_n + length(tr)
      env$rows[[length(env$rows) + 1L]] <- data.frame(
        epoch             = as.integer(epoch),
        epoch_sec         = now() - (env$t_epoch %||% now()),
        train_batches     = length(tr),
        batch_ms_mean     = stat(tr, mean),
        batch_ms_max      = stat(tr, max),
        val_batches       = length(va),
        val_batch_ms_mean = stat(va, mean),
        val_batch_ms_max  = stat(va, max),
        device_mem_peak   = bs$device_mem_peak %||% NA_real_,
        rss_peak          = max_na(env$rss_begin, .ggml_rss_bytes()))
    },

    on_train_end = function(logs, state) {
      env$total_sec <- now() - env$t_train
      env$rss_hwm   <- .ggml_rss_bytes("VmHWM")
      if (isTRUE(verbose)) {
        s <- summary()
        message(sprintf(paste0(
          "Cost: %s trainable parameters, backend %s; %d epoch(s) in %.2f s; ",
          "train batch %.3f ms mean / %.3f ms max; ",
          "device memory peak >= %s; RSS peak >= %s (process high-water %s)"),
          format(s$n_params, big.mark = ",", scientific = FALSE),
          s$backend, s$epochs, s$total_sec, s$batch_ms_mean, s$batch_ms_max,
          fmt_bytes(s$device_mem_peak), fmt_bytes(s$rss_peak),
          fmt_bytes(s$rss_hwm)))
      }
    },

    history = history,
    summary = summary
  ))
}
# ============================================================================
# Early Stopping
# ============================================================================

#' Early stopping callback
#'
#' Stops training when the monitored metric does not improve.
#'
#' @param monitor Metric to monitor: "val_loss", "val_accuracy", "train_loss", "train_accuracy"
#' @param patience Number of epochs with no improvement before stopping
#' @param min_delta Minimum change to qualify as improvement
#' @param mode "min" (lower is better) or "max" (higher is better). "auto" infers from monitor name.
#' @param restore_best_weights If \code{TRUE}, keep a copy of the weights of
#'   the best epoch (in host memory -- one more copy of the weights, never on
#'   the GPU) and put them back when training ends, whether it stopped early
#'   or ran all its epochs. Default \code{FALSE}, as in Keras: the model keeps
#'   the weights of the \emph{last} epoch. Works with \code{ggml_fit()}, not with
#'   the low-level \code{ggml_fit_opt()} family.
#' @details The best epoch is the one with the best value of \code{monitor}
#'   (by \code{min_delta}); \code{cb$best_epoch()} and \code{cb$best()} report
#'   it after the fit, \code{cb$stopped_epoch()} the epoch training stopped at
#'   (0 if it did not stop). When training stops early without
#'   \code{restore_best_weights}, a message names the best epoch, since the
#'   returned weights are those of the last one.
#'
#'   The callback's state (best value, patience counter and, with
#'   \code{restore_best_weights}, the best weights) is saved in a checkpoint by
#'   \code{\link{ggml_callback_model_checkpoint}} and restored on resume.
#' @return List with on_train_begin, on_epoch_end and on_train_end functions;
#'   the state resets at the start of every fit
#' @export
#' @family callbacks
ggml_callback_early_stopping <- function(monitor = "val_loss", patience = 5,
                                          min_delta = 0, mode = "auto",
                                          restore_best_weights = FALSE) {
  if (mode == "auto") {
    mode <- if (grepl("loss", monitor)) "min" else "max"
  }
  stopifnot(is.logical(restore_best_weights), length(restore_best_weights) == 1L,
            !is.na(restore_best_weights))
  best <- if (mode == "min") Inf else -Inf
  wait <- 0L
  best_epoch <- 0L
  last_epoch <- 0L
  stopped_epoch <- 0L
  best_weights <- NULL

  list(
    # every fit starts afresh: the object may be reused across fits
    on_train_begin = function(logs, state) {
      best <<- if (mode == "min") Inf else -Inf
      wait <<- 0L
      best_epoch <<- 0L
      last_epoch <<- 0L
      stopped_epoch <<- 0L
      best_weights <<- NULL
      if (restore_best_weights && !is.function(state$snapshot))
        stop("ggml_callback_early_stopping(restore_best_weights = TRUE) needs ",
             "ggml_fit(); the low-level ggml_fit_opt() family has no model ",
             "whose weights it could copy", call. = FALSE)
      invisible(NULL)
    },
    on_epoch_end = function(epoch, logs, state) {
      last_epoch <<- epoch
      val <- logs[[monitor]]
      if (is.null(val) || is.na(val)) return(invisible(NULL))

      improved <- if (mode == "min") val < best - min_delta else val > best + min_delta
      if (improved) {
        best <<- val
        wait <<- 0L
        best_epoch <<- epoch
        if (restore_best_weights) best_weights <<- state$snapshot()
      } else {
        wait <<- wait + 1L
        if (wait >= patience) {
          message(sprintf("Early stopping at epoch %d (no improvement in %s for %d epochs)",
                          epoch, monitor, patience))
          stopped_epoch <<- epoch
          state$stop <- TRUE
        }
      }
      invisible(NULL)
    },
    on_train_end = function(logs, state) {
      if (best_epoch == 0L || best_epoch == last_epoch) return(invisible(NULL))
      if (restore_best_weights && !is.null(best_weights)) {
        state$restore(best_weights)
        message(sprintf("Restored the weights of epoch %d (best %s = %.6g)",
                        best_epoch, monitor, best))
      } else if (stopped_epoch > 0L) {
        message(sprintf(paste0("The weights are those of epoch %d; the best %s ",
                               "(%.6g) was at epoch %d. Use restore_best_weights = ",
                               "TRUE to keep the best."),
                        last_epoch, monitor, best, best_epoch))
      }
      invisible(NULL)
    },
    get_state = function() list(best = best, wait = wait, best_epoch = best_epoch,
                                last_epoch = last_epoch,
                                stopped_epoch = stopped_epoch,
                                best_weights = best_weights),
    set_state = function(s) {
      best <<- s$best; wait <<- s$wait; best_epoch <<- s$best_epoch
      last_epoch <<- s$last_epoch; stopped_epoch <<- s$stopped_epoch
      best_weights <<- s$best_weights
      invisible(NULL)
    },
    best = function() best,
    best_epoch = function() best_epoch,
    stopped_epoch = function() stopped_epoch
  )
}

# ============================================================================
# LR Schedulers
# ============================================================================

# The optimizer's LR userdata keeps one rate per optimizer (adamw, sgd) and only
# the active one is used. The schedulers used to read and write the adamw slot
# alone, so with optimizer = "sgd" they silently did nothing. Both slots are now
# kept equal: set writes both, get reads adamw (equal to sgd by construction).
.ggml_sched_get_lr <- function(state) {
  as.numeric(.Call("R_ggml_opt_get_lr", state$lr_ud)["adamw"])
}
.ggml_sched_set_lr <- function(state, lr) {
  .Call("R_ggml_opt_set_lr", state$lr_ud, as.numeric(lr), as.numeric(lr))
  invisible(NULL)
}

#' Step decay LR scheduler
#'
#' Reduces LR by a factor every `step_size` epochs.
#'
#' @param step_size Reduce LR every this many epochs
#' @param gamma Multiplicative factor of LR reduction
#' @return List with on_epoch_begin function
#' @export
#' @family callbacks
ggml_schedule_step_decay <- function(step_size = 10, gamma = 0.1) {
  .ggml_cb_stateless(list(
    on_epoch_begin = function(epoch, logs, state) {
      if (epoch > 1 && (epoch - 1) %% step_size == 0) {
        new_lr <- .ggml_sched_get_lr(state) * gamma
        .ggml_sched_set_lr(state, new_lr)
        message(sprintf("Epoch %d: LR reduced to %.6f", epoch, new_lr))
      }
      invisible(NULL)
    }
  ))
}

#' Cosine annealing LR scheduler
#'
#' Anneals LR from initial value to `eta_min` following a cosine curve.
#'
#' @param eta_min Minimum LR at end of schedule
#' @param T_max Total number of epochs (defaults to nepoch from fit state)
#' @return List with on_train_begin and on_epoch_begin functions; eta_max is re-read from the LR at the start of every fit
#' @export
#' @family callbacks
ggml_schedule_cosine_decay <- function(eta_min = 0, T_max = NULL) {
  eta_max <- NULL  # captured at epoch 1 of each fit

  list(
    # eta_max is each fit's own starting LR, not the first fit's
    on_train_begin = function(logs, state) {
      eta_max <<- NULL
      invisible(NULL)
    },
    on_epoch_begin = function(epoch, logs, state) {
      if (is.null(eta_max)) {
        eta_max <<- .ggml_sched_get_lr(state)
      }
      t_max <- if (!is.null(T_max)) T_max else state$nepoch
      new_lr <- eta_min + 0.5 * (eta_max - eta_min) * (1 + cos(pi * (epoch - 1) / t_max))
      .ggml_sched_set_lr(state, new_lr)
      invisible(NULL)
    },
    # a resumed run keeps the first run's starting LR, not the decayed one
    get_state = function() list(eta_max = eta_max),
    set_state = function(s) {
      eta_max <<- s$eta_max
      invisible(NULL)
    }
  )
}

#' Reduce on plateau LR scheduler
#'
#' Reduces LR when a metric stops improving.
#'
#' @param monitor Metric to monitor: "val_loss", "train_loss", etc.
#' @param factor Factor to reduce LR by
#' @param patience Epochs with no improvement before reducing
#' @param min_lr Minimum LR
#' @param min_delta Minimum change to qualify as improvement
#' @param mode "min" or "max". "auto" infers from monitor name.
#' @return List with on_train_begin and on_epoch_end functions; the state resets at the start of every fit
#' @export
#' @family callbacks
ggml_schedule_reduce_on_plateau <- function(monitor = "val_loss", factor = 0.5,
                                             patience = 5, min_lr = 1e-7,
                                             min_delta = 1e-4, mode = "auto") {
  if (mode == "auto") {
    mode <- if (grepl("loss", monitor)) "min" else "max"
  }
  best <- if (mode == "min") Inf else -Inf
  wait <- 0L

  list(
    # every fit starts afresh: the object may be reused across fits
    on_train_begin = function(logs, state) {
      best <<- if (mode == "min") Inf else -Inf
      wait <<- 0L
      invisible(NULL)
    },
    on_epoch_end = function(epoch, logs, state) {
      val <- logs[[monitor]]
      if (is.null(val) || is.na(val)) return(invisible(NULL))

      improved <- if (mode == "min") val < best - min_delta else val > best + min_delta
      if (improved) {
        best <<- val
        wait <<- 0L
      } else {
        wait <<- wait + 1L
        if (wait >= patience) {
          new_lr <- max(.ggml_sched_get_lr(state) * factor, min_lr)
          .ggml_sched_set_lr(state, new_lr)
          message(sprintf("Epoch %d: LR reduced to %.6f (plateau on %s)",
                          epoch, new_lr, monitor))
          wait <<- 0L
        }
      }
      invisible(NULL)
    },
    get_state = function() list(best = best, wait = wait),
    set_state = function(s) {
      best <<- s$best; wait <<- s$wait
      invisible(NULL)
    }
  )
}

# The three schedules below are the remaining values of dials::rate_schedule()
# (as brulee defines them), so a tuned rate_schedule maps one to one. Each takes
# its base rate -- `initial` -- from the optimizer's LR at the first epoch of
# every fit (the learning rate given to the fit), like the cosine schedule.
# Epochs count from 0 in the formulas: the first epoch runs at `initial`.

# A schedule whose LR is f(initial, e) with e = epoch - 1.
.ggml_schedule_formula <- function(f) {
  initial <- NULL
  list(
    on_train_begin = function(logs, state) {
      initial <<- NULL
      invisible(NULL)
    },
    on_epoch_begin = function(epoch, logs, state) {
      if (is.null(initial)) initial <<- .ggml_sched_get_lr(state)
      .ggml_sched_set_lr(state, f(initial, epoch - 1))
      invisible(NULL)
    },
    get_state = function() list(initial = initial),
    set_state = function(s) {
      initial <<- s$initial
      invisible(NULL)
    }
  )
}

#' Time-decay LR scheduler
#'
#' \code{lr = initial / (1 + decay * e)} at epoch \code{e} (counted from 0),
#' where \code{initial} is the learning rate the fit starts with. The
#' \code{"decay_time"} value of \code{dials::rate_schedule()}.
#'
#' @param decay Decay rate (non-negative).
#' @return List with on_train_begin and on_epoch_begin functions.
#' @export
#' @family callbacks
ggml_schedule_decay_time <- function(decay = 1) {
  stopifnot(is.numeric(decay), length(decay) == 1L, decay >= 0)
  .ggml_schedule_formula(function(initial, e) initial / (1 + decay * e))
}

#' Exponential-decay LR scheduler
#'
#' \code{lr = initial * exp(-decay * e)} at epoch \code{e} (counted from 0),
#' where \code{initial} is the learning rate the fit starts with. The
#' \code{"decay_expo"} value of \code{dials::rate_schedule()}.
#'
#' @param decay Decay rate (non-negative).
#' @return List with on_train_begin and on_epoch_begin functions.
#' @export
#' @family callbacks
ggml_schedule_decay_expo <- function(decay = 1) {
  stopifnot(is.numeric(decay), length(decay) == 1L, decay >= 0)
  .ggml_schedule_formula(function(initial, e) initial * exp(-decay * e))
}

#' Cyclic (triangular) LR scheduler
#'
#' The learning rate rises linearly from \code{initial} (the rate the fit starts
#' with) to \code{largest} over \code{step_size} epochs, falls back over the next
#' \code{step_size}, and repeats. The \code{"cyclic"} value of
#' \code{dials::rate_schedule()}.
#'
#' @param largest Peak learning rate.
#' @param step_size Epochs per half cycle (positive).
#' @return List with on_train_begin and on_epoch_begin functions.
#' @export
#' @family callbacks
ggml_schedule_cyclic <- function(largest = 0.1, step_size = 5) {
  stopifnot(is.numeric(largest), length(largest) == 1L, largest > 0,
            is.numeric(step_size), length(step_size) == 1L, step_size > 0)
  .ggml_schedule_formula(function(initial, e) {
    cycle <- floor(1 + e / (2 * step_size))
    x <- abs(e / step_size - 2 * cycle + 1)
    initial + (largest - initial) * max(0, 1 - x)
  })
}
