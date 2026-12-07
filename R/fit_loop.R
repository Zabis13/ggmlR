# R-side training loop for functional models, shared by every batch source.
#
# The functional ggml_fit() has two ways to drive an epoch. A single-input
# model goes through ggml_opt_dataset and ggml_opt_epoch(): batches are sliced
# in C and shuffled by the optimizer context's own std::mt19937, seeded from
# R's RNG at the first shuffle (r_interface_opt.c). A multi-input
# model has no dataset to slice -- one dataset row cannot hold several input
# tensors -- so its batches are assembled here in R and shuffled with sample().
# The two paths therefore draw their shuffles from different RNGs; that split
# predates this file and is not something it introduces.
#
# This loop is written against a batch *source*, so that in-memory indices and a
# user generator are two implementations of one interface rather than two
# loops. A source is a list of three functions:
#
#   steps(phase)        phase is "train" or "val". Number of batches the phase
#                       runs this epoch, or NA when the source decides by
#                       returning NULL (an unbounded or self-terminating
#                       generator).
#   begin_epoch(ep)     Called once per epoch, after the epoch-begin callbacks
#                       and before any batch. The index source reshuffles and
#                       applies augmentation here, in that order, which fixes
#                       the order of R RNG use.
#   batch(phase, i)     The i-th batch (1-based) of the phase:
#                       list(inputs = list(<one vector per input tensor>),
#                            labels = list(<one vector per head>),
#                            n      = <samples in the batch>)
#                       already in ggml layout, or NULL when exhausted.
#
# Only full batches are trained: the graph is built for exactly batch_size
# samples, so a batch of any other size is an error, not padding.

# Internal: run the R-side epoch loop.
#
# `head_names` is NULL for a single trained head and the output names otherwise;
# it switches on the per-head metric matrices. Returns the per-epoch vectors
# (already truncated to the epochs actually run) and the per-head matrices.
nn_fit_rloop <- function(sched, opt_ctx, lr_ud, src, input_tensors,
                         labels_tensors, dropout_masks, batch_size, epochs,
                         callbacks, verbose, head_names = NULL,
                         epoch_offset = 0L) {
  n_head <- length(head_names)

  train_loss_vec <- numeric(epochs)
  train_acc_vec  <- numeric(epochs)
  val_loss_vec   <- numeric(epochs)
  val_acc_vec    <- numeric(epochs)

  # Per-head metric matrices, [epochs x n_head], with the same shape and column
  # names ggml_fit_opt_multi() returns, so the history assembly at the end of
  # ggml_fit() treats both paths alike.
  head_loss_mat <- head_acc_mat <- val_head_loss_mat <- val_head_acc_mat <- NULL
  if (n_head > 1L) {
    new_head_mat <- function() {
      matrix(NA_real_, nrow = epochs, ncol = n_head,
             dimnames = list(NULL, head_names))
    }
    head_loss_mat     <- new_head_mat()
    head_acc_mat      <- new_head_mat()
    val_head_loss_mat <- new_head_mat()
    val_head_acc_mat  <- new_head_mat()
  }

  result_train <- ggml_opt_result_init()
  result_val   <- ggml_opt_result_init()
  on.exit({
    ggml_opt_result_free(result_train)
    ggml_opt_result_free(result_val)
  }, add = TRUE)

  # Mutable state shared with callbacks -- same contract as ggml_fit_opt().
  cb_state <- new.env(parent = emptyenv())
  cb_state$stop   <- FALSE
  cb_state$lr_ud  <- lr_ud
  cb_state$nepoch <- as.integer(epoch_offset + epochs)

  # One phase of one epoch. Returns the number of batches run.
  run_phase <- function(phase, backward, result, epoch) {
    n_steps <- src$steps(phase)
    i <- 0L
    repeat {
      if (!is.na(n_steps) && i >= n_steps) break
      b <- src$batch(phase, i + 1L)
      if (is.null(b)) {
        # A declared length is a promise; running out early means the source
        # broke it, and training on a truncated epoch would hide that.
        if (!is.na(n_steps)) {
          stop(sprintf(paste0("%s source returned NULL at step %d of %d in ",
                              "epoch %d: it promised %d batch(es) per epoch. ",
                              "A finite generator must reset itself before ",
                              "returning NULL, or the step count is too large."),
                       phase, i + 1L, n_steps, epoch, n_steps), call. = FALSE)
        }
        break
      }
      i <- i + 1L
      if (!identical(as.integer(b$n), as.integer(batch_size))) {
        stop(sprintf(paste0("%s batch %d has %d sample(s) but the graph was ",
                            "built for exactly %d. Only full batches are ",
                            "trained; drop or pad the remainder yourself."),
                     phase, i, as.integer(b$n), as.integer(batch_size)),
             call. = FALSE)
      }
      for (k in seq_along(input_tensors)) {
        ggml_backend_tensor_set_data(input_tensors[[k]], b$inputs[[k]])
      }
      for (k in seq_along(labels_tensors)) {
        ggml_backend_tensor_set_data(labels_tensors[[k]], b$labels[[k]])
      }
      if (backward) nn_dropout_fill(dropout_masks, train = TRUE)  # per batch
      ggml_opt_alloc(opt_ctx, backward = backward)
      ggml_opt_eval(opt_ctx, result)
      .ggml_cb_batch_tick(batch_rec, if (backward) 0L else 1L)
    }
    i
  }

  epochs_run <- 0L
  .ggml_cb_attach(cb_state, opt_ctx,
                  if (is.function(src$get_state)) list(get = src$get_state, set = src$set_state))
  batch_rec <- .ggml_cb_batch_setup(callbacks, cb_state, sched, opt_ctx)
  .ggml_cb_train_begin(callbacks, cb_state)
  for (ep in .ggml_fit_epochs(epochs)) {
    epoch <- epoch_offset + ep   # what callbacks, schedules and the history see
    logs <- list()
    for (cb in callbacks) {
      if (is.function(cb$on_epoch_begin)) cb$on_epoch_begin(epoch, logs, cb_state)
      if (isTRUE(cb_state$stop)) break
    }
    if (isTRUE(cb_state$stop)) break

    src$begin_epoch(ep)

    # See ggml_fit_opt(): an R-side loop re-syncs the thread count itself.
    .ggml_sched_sync_threads(sched)

    if (verbose > 0L) cat(sprintf("Epoch %d/%d:\n", epoch, epoch_offset + epochs))

    ggml_opt_result_reset(result_train)
    ggml_opt_result_reset(result_val)

    .ggml_cb_batch_reset(batch_rec)
    run_phase("train", backward = TRUE, result_train, epoch)

    # Validation batches (forward only), dropout off.
    n_val_run <- 0L
    n_val_steps <- src$steps("val")
    if (is.na(n_val_steps) || n_val_steps > 0) {
      nn_dropout_fill(dropout_masks, train = FALSE)
      n_val_run <- run_phase("val", backward = FALSE, result_val, epoch)
    }

    tl <- ggml_opt_result_loss(result_train)
    ta <- ggml_opt_result_accuracy(result_train)
    vl <- ggml_opt_result_loss(result_val)
    va <- ggml_opt_result_accuracy(result_val)

    train_loss_vec[ep] <- tl[["loss"]]
    train_acc_vec[ep]  <- ta[["accuracy"]]
    val_loss_vec[ep]   <- if (n_val_run > 0L) vl[["loss"]]     else NA_real_
    val_acc_vec[ep]    <- if (n_val_run > 0L) va[["accuracy"]] else NA_real_

    if (verbose > 0L) {
      cat(sprintf("  train_loss=%.4f  train_acc=%.4f",
                  train_loss_vec[ep], train_acc_vec[ep]))
      if (!is.na(val_loss_vec[ep]))
        cat(sprintf("  val_loss=%.4f  val_acc=%.4f",
                    val_loss_vec[ep], val_acc_vec[ep]))
      cat("\n")
    }
    epochs_run <- ep

    logs$train_loss     <- train_loss_vec[ep]
    logs$train_accuracy <- train_acc_vec[ep]
    logs$val_loss       <- val_loss_vec[ep]
    logs$val_accuracy   <- val_acc_vec[ep]

    # Per-head metrics, same keys and semantics as ggml_fit_opt_multi(): both
    # phases carry an explicit prefix so a head named "val_x" cannot collide
    # with another head's validation key. A result only holds heads once an
    # epoch has accumulated into it, so its own head count decides what can be
    # read rather than n_head.
    if (n_head > 1L) {
      n_res_train <- ggml_opt_result_n_loss(result_train)
      n_res_val   <- if (n_val_run > 0L) ggml_opt_result_n_loss(result_val) else 0L
      for (i in seq_len(n_head)) {
        nm <- head_names[i]
        if (i <= n_res_train) {
          head_loss_mat[ep, i] <- ggml_opt_result_loss_i(result_train, i)[["loss"]]
          head_acc_mat[ep, i]  <- ggml_opt_result_accuracy_i(result_train, i)[["accuracy"]]
        }
        # unname(): the matrices carry the head names as column names, which a
        # scalar subset would drag into `logs` -- callbacks compare these
        # against plain numbers, so they must stay bare.
        logs[[paste0("train_", nm, "_loss")]]     <- unname(head_loss_mat[ep, i])
        logs[[paste0("train_", nm, "_accuracy")]] <- unname(head_acc_mat[ep, i])

        if (i <= n_res_val) {
          val_head_loss_mat[ep, i] <- ggml_opt_result_loss_i(result_val, i)[["loss"]]
          val_head_acc_mat[ep, i]  <- ggml_opt_result_accuracy_i(result_val, i)[["accuracy"]]
        }
        logs[[paste0("val_", nm, "_loss")]]     <- unname(val_head_loss_mat[ep, i])
        logs[[paste0("val_", nm, "_accuracy")]] <- unname(val_head_acc_mat[ep, i])
      }
    }

    .ggml_cb_batch_collect(batch_rec, cb_state)
    for (cb in callbacks) {
      if (is.function(cb$on_epoch_end)) cb$on_epoch_end(epoch, logs, cb_state)
      if (isTRUE(cb_state$stop)) break
    }
    .ggml_cb_after_epoch(callbacks, epoch, logs, cb_state)
    if (isTRUE(cb_state$stop)) break
  }
  .ggml_cb_train_end(callbacks, cb_state)

  # Drop the tail of epochs a callback cut short, and the head of those a
  # resumed fit did not run (ggml_fit(resume = ) puts the checkpoint's back).
  off  <- .ggml_fit_resume_epoch()
  keep <- seq.int(off + 1L, length.out = max(0L, epochs_run - off))
  rows <- function(m) if (is.null(m)) NULL else m[keep, , drop = FALSE]
  list(
    train_loss        = train_loss_vec[keep],
    train_accuracy    = train_acc_vec[keep],
    val_loss          = val_loss_vec[keep],
    val_accuracy      = val_acc_vec[keep],
    head_loss         = rows(head_loss_mat),
    head_accuracy     = rows(head_acc_mat),
    val_head_loss     = rows(val_head_loss_mat),
    val_head_accuracy = rows(val_head_acc_mat),
    epochs_run        = length(keep),
    epoch             = epoch_offset + keep
  )
}

# Internal: batch source over in-memory data (ggml layout), by sample index.
#
# This is the logic the multi-input path of ggml_fit() always had, moved behind
# the source interface unchanged:
#   * the first n_train samples (after the initial permutation) train, the
#     rest validate; only whole batches are used, the remainder is dropped
#     silently;
#   * shuffle_all permutes everything once, here at construction -- the caller
#     builds the source at the point in the R RNG stream where that draw has
#     always happened;
#   * each epoch, shuffle reshuffles the training portion only (or everything
#     when there is no validation portion), then augment rewrites this epoch's
#     copy of the first input's training rows. Validation reads the original.
nn_index_source <- function(x_ggml, y_ggml, ne_per_input, ne_label,
                            labels_offs, label_widths, n_samples, n_train,
                            batch_size, shuffle, shuffle_all,
                            augment = NULL, aug_shape = NULL) {
  ne_datapoint <- sum(ne_per_input)
  n_batches <- c(train = n_train %/% batch_size,
                 val   = (n_samples - n_train) %/% batch_size)

  # There is no ggml_opt_dataset on this path, so shuffling is a permutation of
  # 0-based sample indices. Same contract as ggml_fit_opt(): permute everything
  # once before the split, then only the training portion each epoch, leaving
  # the validation samples fixed.
  perm <- seq_len(n_samples) - 1L
  if (shuffle_all) perm <- sample(perm)
  x_train <- x_ggml

  list(
    steps = function(phase) unname(n_batches[[phase]]),

    # Checkpoint/resume: the permutation is shuffled further every epoch, so
    # it is state of its own, next to R's RNG.
    get_state = function() list(kind = "index", perm = perm),
    set_state = function(s) {
      p <- as.integer(s$perm)
      if (!identical(s$kind, "index") || length(p) != n_samples ||
          !setequal(p, seq_len(n_samples) - 1L))
        stop("resume: the checkpoint's sample order does not fit this data ",
             "(different number of samples, or a different kind of fit)", call. = FALSE)
      perm <<- p
      invisible(NULL)
    },

    begin_epoch = function(ep) {
      if (shuffle && n_train > 1L && n_train < n_samples) {
        perm[seq_len(n_train)] <<- sample(perm[seq_len(n_train)])
      } else if (shuffle && n_train == n_samples && n_samples > 1L) {
        perm <<- sample(perm)
      }
      # augment: this epoch's copy of the data with the first input's training
      # rows transformed; validation batches keep reading x_ggml.
      x_train <<- if (is.null(augment)) x_ggml else
        .aug_epoch_flat(x_ggml, ne_datapoint, aug_shape,
                        perm[seq_len(n_train)] + 1L, augment)
      invisible(NULL)
    },

    batch = function(phase, i) {
      if (i > n_batches[[phase]]) return(NULL)
      base <- if (phase == "train") 0L else n_train
      idx  <- perm[base + (i - 1L) * batch_size + seq_len(batch_size)]
      x    <- if (phase == "train") x_train else x_ggml
      list(
        inputs = nn_gather_inputs_idx(x, ne_per_input, idx),
        labels = lapply(seq_along(label_widths), function(k)
          nn_gather_labels_head(y_ggml, ne_label, idx,
                                labels_offs[[k]], label_widths[[k]])),
        n = length(idx))
    }
  )
}

# Internal: the ggml_history of a functional fit, shared by the in-memory and
# the generator paths so that both report the same columns.
#
# `head_names` is NULL unless several heads were trained; then the per-head
# columns are added and, with drop_accuracy, the aggregate accuracy removed.
# `epoch_offset` shifts the epoch column (initial_epoch of a resumed run).
nn_fit_history <- function(train_loss, train_acc, val_loss, val_acc,
                           head_names = NULL,
                           head_loss = NULL, head_acc = NULL,
                           val_head_loss = NULL, val_head_acc = NULL,
                           drop_accuracy = FALSE, epoch_offset = 0L) {
  hist_list <- list(
    train_loss     = train_loss,
    train_accuracy = train_acc,
    val_loss       = val_loss,
    val_accuracy   = val_acc,
    epochs         = as.integer(epoch_offset) + seq_along(train_loss)
  )
  # Several trained heads: no aggregate accuracy (as in Keras). It used to be
  # head 0's accuracy under the model-wide name; the per-head
  # train_<output>_accuracy columns below are the real metrics.
  if (drop_accuracy) {
    hist_list$train_accuracy <- NULL
    hist_list$val_accuracy   <- NULL
  }

  # Per-head metrics, named after the output layers ("train_<output>_loss",
  # "val_<output>_loss"), so it is visible which head is not learning -- the
  # aggregate train_loss can fall while one head stalls. These are the same
  # keys the callbacks see in `logs`, so a monitor= naming one of them matches
  # a column here. Both phases are prefixed, so an output named "val_x" cannot
  # collide with another output's validation column.
  if (length(head_names) > 0L) {
    n_ep <- length(train_loss)
    # A column is reported only if it holds something: accuracy exists for
    # cross-entropy heads only, and the validation columns are all-NA without a
    # validation split.
    # unname(): the matrices carry the head names as column names, and a
    # single-epoch subset would keep one as the vector's name -- so the columns
    # would be named for epochs = 1 and bare otherwise.
    put_col <- function(key, mat, i) {
      if (is.null(mat)) return(invisible(NULL))
      col <- unname(mat[seq_len(n_ep), i])
      if (all(is.na(col))) return(invisible(NULL))
      hist_list[[key]] <<- col
    }
    for (i in seq_along(head_names)) {
      nm <- head_names[[i]]
      hist_list[[paste0("train_", nm, "_loss")]] <- unname(head_loss[seq_len(n_ep), i])
      put_col(paste0("train_", nm, "_accuracy"), head_acc,      i)
      put_col(paste0("val_", nm, "_loss"),       val_head_loss, i)
      put_col(paste0("val_", nm, "_accuracy"),   val_head_acc,  i)
    }
  }

  structure(hist_list, class = "ggml_history")
}
