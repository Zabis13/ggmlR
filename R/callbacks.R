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
  for (cb in callbacks) {
    if (is.function(cb$on_train_begin)) cb$on_train_begin(list(), state)
  }
  invisible(NULL)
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
#' @return List with on_train_begin and on_epoch_end functions; the state resets at the start of every fit
#' @export
#' @family callbacks
ggml_callback_early_stopping <- function(monitor = "val_loss", patience = 5,
                                          min_delta = 0, mode = "auto") {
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
          message(sprintf("Early stopping at epoch %d (no improvement in %s for %d epochs)",
                          epoch, monitor, patience))
          state$stop <- TRUE
        }
      }
      invisible(NULL)
    }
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
  list(
    on_epoch_begin = function(epoch, logs, state) {
      if (epoch > 1 && (epoch - 1) %% step_size == 0) {
        new_lr <- .ggml_sched_get_lr(state) * gamma
        .ggml_sched_set_lr(state, new_lr)
        message(sprintf("Epoch %d: LR reduced to %.6f", epoch, new_lr))
      }
      invisible(NULL)
    }
  )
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
