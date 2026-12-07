# Checkpoints during ggml_fit().
#
# A checkpoint is one ggml_serialize_model() file (safe format, CRC) whose
# payload carries, next to the model, a `checkpoint` field: the epoch, the
# history so far, the optimizer state (Adam moments, step, LR) and the state of
# every callback that has get_state(). One file, so model and optimizer state
# cannot drift apart; written to a temporary file in the same directory and
# renamed over the target, so an interrupted write leaves the previous
# checkpoint intact. ggml_unserialize_model() reads such a file as a model.

NN_CKPT_VERSION <- 1L

# "{epoch}" / "{epoch:03d}" in a file name -> the epoch number.
.ggml_ckpt_path <- function(filepath, epoch) {
  out <- gsub("\\{epoch\\}", as.character(epoch), filepath)
  m <- regmatches(out, gregexpr("\\{epoch:0?[0-9]+d\\}", out))[[1L]]
  for (tok in unique(m)) {
    width <- as.integer(sub("\\{epoch:0?([0-9]+)d\\}", "\\1", tok))
    out <- gsub(tok, formatC(epoch, width = width, flag = "0"), out, fixed = TRUE)
  }
  out
}

# Write bytes to `path` atomically: a temporary file in the same directory
# (same file system), then a rename over the target.
.ggml_write_atomic <- function(bytes, path) {
  dir <- dirname(path)
  if (!dir.exists(dir)) dir.create(dir, recursive = TRUE)
  tmp <- tempfile(pattern = paste0(".", basename(path), ".tmp-"), tmpdir = dir)
  on.exit(if (file.exists(tmp)) unlink(tmp), add = TRUE)
  writeBin(bytes, tmp)
  if (!isTRUE(file.rename(tmp, path))) {
    # A platform that will not rename over an existing file: the only window
    # in which no checkpoint exists is between these two calls.
    unlink(path)
    if (!isTRUE(file.rename(tmp, path)))
      stop(sprintf("could not write checkpoint '%s'", path), call. = FALSE)
  }
  invisible(path)
}

# The checkpoint bytes for the current state of a fit.
.ggml_ckpt_bytes <- function(state, epoch, history, save_optimizer, allow_code) {
  cbs <- state$callbacks
  cb_states <- lapply(cbs, function(cb)
    if (is.function(cb$get_state)) list(state = cb$get_state()) else NULL)
  payload <- nn_model_payload(state$model())
  payload$checkpoint <- list(
    version   = NN_CKPT_VERSION,
    epoch     = as.integer(epoch),
    history   = history,
    opt_state = if (save_optimizer) unclass(state$opt_state()),
    n_callbacks = length(cbs),
    callbacks = cb_states,
    data      = if (is.function(state$data_state)) state$data_state(),
    r_seed    = get0(".Random.seed", envir = globalenv(), inherits = FALSE))
  nn_ser_pack(payload, allow_code, "ggml_callback_model_checkpoint()")
}

#' Save the Model During Training
#'
#' A callback for \code{\link{ggml_fit}} that writes checkpoints: every
#' \code{every_n_epochs} epochs, or only when \code{monitor} improves
#' (\code{save_best_only}).
#'
#' @section File:
#' A checkpoint is a \code{\link{ggml_serialize_model}} file -- the safe format
#' with a CRC, nothing executed on load, readable on any backend. Next to the
#' model it holds the epoch, the history so far, the optimizer state (Adam
#' moments, step counter and learning rate; \code{save_optimizer = FALSE} omits
#' them) and the state of the callbacks that have one (early stopping,
#' reduce-on-plateau, the LR schedules, this callback). Everything is in one
#' file, so model and optimizer state cannot disagree.
#'
#' The file is written to a temporary file in the same directory and renamed
#' over the target: a run interrupted in the middle of a write leaves the
#' previous checkpoint intact (rename is atomic on POSIX file systems; on
#' platforms that cannot rename over an existing file there is a short window
#' without one).
#'
#' Read the model back with
#' \code{ggml_unserialize_model(readBin(path, "raw", file.size(path)))}.
#'
#' @section Batch normalization:
#' Batch-norm running statistics are calibrated at the end of
#' \code{ggml_fit()}. A checkpoint written during training holds those of the
#' previous calibration (or the initial ones). Training does not use them, so
#' resuming is unaffected; for inference from a mid-training checkpoint,
#' recalibrate (one \code{ggml_fit()} epoch, or the end of the resumed run).
#'
#' @section Callback order:
#' The checkpoint is written after every callback has handled the epoch, also
#' in the epoch early stopping ends training, so the saved callback states
#' include that epoch whatever the order of the \code{callbacks} list.
#'
#' @param filepath File to write. \code{"{epoch}"} or \code{"{epoch:03d}"} in
#'   the name is replaced by the epoch number; without it every save
#'   overwrites the same file.
#' @param monitor Metric for \code{save_best_only}, as in
#'   \code{\link{ggml_callback_early_stopping}}.
#' @param mode \code{"min"}, \code{"max"} or \code{"auto"} (from the name).
#' @param save_best_only Save only when \code{monitor} improves on the best
#'   value so far. An epoch without the metric (no validation data) is skipped
#'   with a warning, once.
#' @param every_n_epochs Save every this many epochs (checked before
#'   \code{save_best_only}).
#' @param keep Keep only the last \code{keep} files this callback wrote
#'   (older ones are deleted); \code{NULL} keeps all. Meaningful with
#'   \code{"{epoch}"} in \code{filepath}.
#' @param save_optimizer Store the optimizer state (needed to resume
#'   exactly). An epoch that ends inside a gradient-accumulation period has no
#'   storable optimizer state; it is then skipped with a warning.
#' @param allow_code Store a model with custom layers (R code); see
#'   \code{\link{ggml_serialize_model}}.
#' @param verbose Print a line per save.
#' @return A callback (list) for \code{ggml_fit(callbacks = )}. \code{cb$files()}
#'   lists the files it wrote and still keeps, \code{cb$best()} the best value.
#' @seealso \code{\link{ggml_callback_early_stopping}}, \code{\link{ggml_serialize_model}}
#' @export
#' @family callbacks
ggml_callback_model_checkpoint <- function(filepath, monitor = "val_loss",
                                           mode = "auto", save_best_only = FALSE,
                                           every_n_epochs = 1L, keep = NULL,
                                           save_optimizer = TRUE,
                                           allow_code = FALSE, verbose = TRUE) {
  stopifnot(is.character(filepath), length(filepath) == 1L, nzchar(filepath),
            is.numeric(every_n_epochs), length(every_n_epochs) == 1L,
            every_n_epochs >= 1,
            is.null(keep) || (is.numeric(keep) && length(keep) == 1L && keep >= 1),
            is.logical(save_best_only), length(save_best_only) == 1L,
            is.logical(save_optimizer), length(save_optimizer) == 1L)
  if (mode == "auto") mode <- if (grepl("loss", monitor)) "min" else "max"
  every_n_epochs <- as.integer(every_n_epochs)
  best <- if (mode == "min") Inf else -Inf
  files <- character(0)
  history <- list()
  warned <- FALSE
  warned_cb <- FALSE

  list(
    on_train_begin = function(logs, state) {
      best <<- if (mode == "min") Inf else -Inf
      files <<- character(0)
      history <<- list()
      warned <<- FALSE
      warned_cb <<- FALSE
      if (!is.function(state$model))
        stop("ggml_callback_model_checkpoint() needs ggml_fit(); the low-level ",
             "ggml_fit_opt() family has no model to save", call. = FALSE)
      invisible(NULL)
    },
    after_epoch = function(epoch, logs, state) {
      history[[length(history) + 1L]] <<- c(list(epoch = as.integer(epoch)), logs)
      if (epoch %% every_n_epochs != 0L) return(invisible(NULL))
      if (save_best_only) {
        val <- logs[[monitor]]
        if (is.null(val) || is.na(val)) {
          if (!warned) warning(sprintf(
            "ggml_callback_model_checkpoint(): '%s' is not available (epoch %d); nothing saved",
            monitor, epoch), call. = FALSE)
          warned <<- TRUE
          return(invisible(NULL))
        }
        improved <- if (mode == "min") val < best else val > best
        if (!improved) return(invisible(NULL))
        best <<- val
      }
      if (save_optimizer) {
        ok <- tryCatch({ state$opt_state(); TRUE }, error = function(e) {
          warning(sprintf("ggml_callback_model_checkpoint(): epoch %d not saved: %s",
                          epoch, conditionMessage(e)), call. = FALSE)
          FALSE
        })
        if (!ok) return(invisible(NULL))
      }
      if (!warned_cb) {
        cbs <- state$callbacks
        unsaved <- which(vapply(cbs, function(cb)
          !is.function(cb$get_state) && !isTRUE(attr(cb, "ggml_stateless")), NA))
        if (length(unsaved)) warning(sprintf(paste0(
          "ggml_callback_model_checkpoint(): callback(s) %s have no get_state(); ",
          "any state they keep is not in the checkpoint, and a resumed run may ",
          "differ from an uninterrupted one"),
          paste(unsaved, collapse = ", ")), call. = FALSE)
        warned_cb <<- TRUE
      }
      path <- .ggml_ckpt_path(filepath, epoch)
      files <<- c(setdiff(files, path), path)
      if (!is.null(keep) && length(files) > keep) {
        drop <- utils::head(files, length(files) - keep)
        files <<- utils::tail(files, keep)
      } else drop <- character(0)
      bytes <- .ggml_ckpt_bytes(state, epoch, history, save_optimizer, allow_code)
      .ggml_write_atomic(bytes, path)
      unlink(drop)
      if (verbose) message(sprintf("Epoch %d: checkpoint saved to %s", epoch, path))
      invisible(NULL)
    },
    get_state = function() list(best = best, files = files, history = history,
                                warned = warned),
    set_state = function(s) {
      best <<- s$best; files <<- as.character(unlist(s$files))
      history <<- s$history; warned <<- isTRUE(s$warned)
      invisible(NULL)
    },
    files = function() files,
    best = function() best
  )
}

# A checkpoint file -> its `checkpoint` field (NULL for a plain model file).
.ggml_ckpt_read <- function(path, trusted = FALSE) {
  if (!file.exists(path)) stop(sprintf("checkpoint '%s' does not exist", path), call. = FALSE)
  nn_ser_payload(readBin(path, "raw", file.size(path)), trusted)$checkpoint
}
