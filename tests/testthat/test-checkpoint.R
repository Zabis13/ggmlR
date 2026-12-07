# Checkpoints, part A: state$snapshot()/restore() in every epoch loop,
# early stopping with restore_best_weights, the checkpoint callback.

test_that("snapshot()/restore() have the same semantics in every epoch loop", {
  ggml_set_n_threads(2L)
  for (nm in names(ck_cases())) {
    cs <- ck_cases()[[nm]]
    snap <- NULL; after <- NULL
    probe <- list(
      on_epoch_end = function(epoch, logs, state) {
        if (epoch == 1L) snap <<- state$snapshot()
      },
      on_train_end = function(logs, state) {
        state$restore(snap)
        after <<- state$snapshot()
      })
    m3 <- cs$fit(cs$build(), 3L, list(probe))
    expect_s3_class(snap, "ggml_weights_snapshot")
    expect_identical(after, snap, label = nm)
    # the restored weights are what the fit returns: same as one epoch
    m1 <- cs$fit(cs$build(), 1L, list())
    expect_identical(cs$pred(m3), cs$pred(m1), label = nm)
    ck_free(m3); ck_free(m1)
  }
})

test_that("restore() refuses a snapshot of another model, by name and shape", {
  ggml_set_n_threads(2L)
  cs <- ck_cases()
  other <- NULL
  grab <- list(on_epoch_end = function(epoch, logs, state) other <<- state$snapshot())
  m <- cs$multi_input$fit(cs$multi_input$build(), 1L, list(grab))
  ck_free(m)
  bad <- list(on_epoch_end = function(epoch, logs, state) state$restore(other))
  expect_error(cs$sequential$fit(cs$sequential$build(), 1L, list(bad)),
               "does not match this model's parameters")

  # same names, other shapes
  wrong <- NULL
  grab2 <- list(on_epoch_end = function(epoch, logs, state) {
    s <- state$snapshot()
    s$shapes[[1L]] <- rev(s$shapes[[1L]]) + 1L
    wrong <<- s
  })
  m <- cs$sequential$fit(cs$sequential$build(), 1L, list(grab2))
  ck_free(m)
  bad2 <- list(on_epoch_end = function(epoch, logs, state) state$restore(wrong))
  expect_error(cs$sequential$fit(cs$sequential$build(), 1L, list(bad2)),
               "has shape .* in the snapshot")
  expect_error(cs$sequential$fit(cs$sequential$build(), 1L,
                                 list(list(on_epoch_end = function(e, l, s) s$restore(list())))),
               "must come from state\\$snapshot\\(\\)")
})

test_that("early stopping: restore_best_weights, best epoch, message", {
  ggml_set_n_threads(2L)
  cs <- ck_cases()$sequential
  # 'max' on a falling loss: epoch 1 is the best, stop at 1 + patience
  es <- ggml_callback_early_stopping(monitor = "train_loss", mode = "max",
                                     patience = 2L, restore_best_weights = TRUE)
  expect_message(m <- cs$fit(cs$build(), 10L, list(es)), "Restored the weights of epoch 1")
  expect_identical(es$best_epoch(), 1L)
  expect_identical(es$stopped_epoch(), 3L)
  m1 <- cs$fit(cs$build(), 1L, list())
  expect_identical(cs$pred(m), cs$pred(m1))
  ck_free(m); ck_free(m1)

  es2 <- ggml_callback_early_stopping(monitor = "train_loss", mode = "max", patience = 2L)
  expect_message(m <- cs$fit(cs$build(), 10L, list(es2)),
                 "weights are those of epoch 3; the best train_loss .* at epoch 1")
  m3 <- cs$fit(cs$build(), 3L, list())
  expect_identical(cs$pred(m), cs$pred(m3))
  ck_free(m); ck_free(m3)

  # no message when the last epoch is the best
  es3 <- ggml_callback_early_stopping(monitor = "train_loss", patience = 2L)
  expect_no_message(m <- cs$fit(cs$build(), 3L, list(es3)))
  ck_free(m)
})

test_that("restore_best_weights needs ggml_fit(), not the low-level loop", {
  es <- ggml_callback_early_stopping(restore_best_weights = TRUE)
  st <- new.env()
  ggmlR:::.ggml_cb_attach(st, NULL)            # no fit context
  expect_error(es$on_train_begin(list(), st), "needs ggml_fit\\(\\)")
  ck <- ggml_callback_model_checkpoint(tempfile())
  expect_error(ck$on_train_begin(list(), st), "needs ggml_fit\\(\\)")
})

test_that("checkpoint callback: one file per epoch, keep, content, atomic", {
  ggml_set_n_threads(2L)
  dir <- withr::local_tempdir()
  for (nm in c("sequential", "multi_head", "multi_input", "fun_generator")) {
    cs <- ck_cases()[[nm]]
    ck <- ggml_callback_model_checkpoint(file.path(dir, nm, "ck-{epoch:02d}.ggmlr"),
                                         keep = 2L, verbose = FALSE)
    m <- cs$fit(cs$build(), 4L, list(ck))
    files <- sort(list.files(file.path(dir, nm)))
    expect_identical(files, c("ck-03.ggmlr", "ck-04.ggmlr"), label = nm)
    expect_identical(basename(ck$files()), files)
    last <- file.path(dir, nm, "ck-04.ggmlr")
    m4 <- ggml_unserialize_model(readBin(last, "raw", file.size(last)), backend = "cpu")
    expect_identical(cs$pred(m4), cs$pred(m), label = nm)
    meta <- ggmlR:::.ggml_ckpt_read(last)
    expect_identical(meta$epoch, 4L)
    expect_length(meta$history, 4L)
    expect_identical(meta$opt_state$optimizer, "adamw")
    expect_gt(meta$opt_state$iter, 0)
    expect_identical(meta$n_callbacks, 1L)
    ck_free(m); ck_free(m4)
  }
  # no temporary files left behind
  expect_length(list.files(dir, pattern = "\\.tmp-", recursive = TRUE, all.files = TRUE), 0L)
})

test_that("save_best_only writes only on improvement; missing monitor warns once", {
  ggml_set_n_threads(2L)
  dir <- withr::local_tempdir()
  cs <- ck_cases()$sequential
  # 'max' on a falling loss: only epoch 1 improves
  ck <- ggml_callback_model_checkpoint(file.path(dir, "b-{epoch}.ggmlr"),
                                       monitor = "train_loss", mode = "max",
                                       save_best_only = TRUE, verbose = FALSE)
  m <- cs$fit(cs$build(), 3L, list(ck))
  expect_identical(list.files(dir), "b-1.ggmlr")
  ck_free(m)

  ck2 <- ggml_callback_model_checkpoint(file.path(dir, "v.ggmlr"),
                                        save_best_only = TRUE, verbose = FALSE)
  w <- character(0)
  m <- withCallingHandlers(cs$fit(cs$build(), 3L, list(ck2)),
                           warning = function(e) {
                             w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning")
                           })
  expect_length(grep("'val_loss' is not available", w), 1L)
  expect_false(file.exists(file.path(dir, "v.ggmlr")))
  ck_free(m)
})

test_that("the checkpoint holds callback states; user callbacks without get_state warn once", {
  ggml_set_n_threads(2L)
  dir <- withr::local_tempdir()
  cs <- ck_cases()$sequential
  es <- ggml_callback_early_stopping(monitor = "train_loss", patience = 50L,
                                     restore_best_weights = TRUE)
  user <- list(on_epoch_end = function(epoch, logs, state) invisible(NULL))
  ck <- ggml_callback_model_checkpoint(file.path(dir, "c.ggmlr"), verbose = FALSE)
  w <- character(0)
  m <- withCallingHandlers(
    cs$fit(cs$build(), 2L, list(ck, es, user, ggml_schedule_step_decay())),
    warning = function(e) { w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") })
  expect_length(grep("callback\\(s\\) 3 have no get_state", w), 1L)
  meta <- ggmlR:::.ggml_ckpt_read(file.path(dir, "c.ggmlr"))
  expect_identical(meta$n_callbacks, 4L)
  expect_identical(meta$callbacks[[2L]]$state$best_epoch, 2L)
  expect_s3_class(meta$callbacks[[2L]]$state$best_weights, "ggml_weights_snapshot")
  expect_null(meta$callbacks[[3L]])
  expect_null(meta$callbacks[[4L]])
  ck_free(m)
})

test_that("checkpoint path template", {
  p <- ggmlR:::.ggml_ckpt_path
  expect_identical(p("a/m-{epoch}.g", 7L), "a/m-7.g")
  expect_identical(p("m-{epoch:03d}-{epoch}.g", 7L), "m-007-7.g")
  expect_identical(p("fixed.g", 7L), "fixed.g")
})
