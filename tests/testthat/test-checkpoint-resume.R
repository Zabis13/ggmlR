# Checkpoints, part B: ggml_fit(resume = ). An uninterrupted run of 2N epochs
# against N epochs, a crash, and a resumed run up to 2N: the same weights and
# the same history, bit for bit on the CPU -- in every epoch loop, with
# shuffling, validation, early stopping (restore_best_weights) and a cosine LR
# schedule in play.

# Dies at the start of epoch `at` (0: never). Has get_state(), so the
# checkpoint holds every callback's state.
rs_crash <- function(at = 0L) list(
  on_epoch_begin = function(epoch, logs, state)
    if (epoch == at) stop("simulated crash"),
  get_state = function() list(),
  set_state = function(s) invisible(NULL))

rs_callbacks <- function(path, crash_at = 0L) list(
  ggml_callback_model_checkpoint(path, verbose = FALSE),
  ggml_callback_early_stopping(monitor = "train_loss", patience = 50L,
                               restore_best_weights = TRUE),
  ggml_schedule_cosine_decay(),
  rs_crash(crash_at))

test_that("N epochs + checkpoint + resume to 2N == 2N epochs, in every loop", {
  ggml_set_n_threads(2L)
  dir <- withr::local_tempdir()
  for (nm in names(ck_cases())) {
    cs <- ck_cases()[[nm]]
    in_memory <- !grepl("generator", nm)
    extra <- if (in_memory) list(shuffle = TRUE, validation_split = 0.25) else list()
    run <- function(m, cbs, ...) do.call(cs$fit, c(list(m, 4L, cbs), extra, list(...)))

    full <- run(cs$build(), rs_callbacks(file.path(dir, paste0(nm, "-full.ck"))))

    ck <- file.path(dir, paste0(nm, ".ck"))
    expect_error(run(cs$build(), rs_callbacks(ck, crash_at = 3L)), "simulated crash",
                 label = nm)
    expect_identical(ggmlR:::.ggml_ckpt_read(ck)$epoch, 2L, label = nm)
    resumed <- run(cs$build(), rs_callbacks(ck), resume = ck)

    expect_identical(cs$pred(resumed), cs$pred(full), label = nm)
    expect_identical(unclass(resumed$history), unclass(full$history), label = nm)
    expect_identical(resumed$history$epochs, 1:4, label = nm)
    ck_free(full); ck_free(resumed)
  }
})

test_that("resume refuses what it cannot continue", {
  ggml_set_n_threads(2L)
  dir <- withr::local_tempdir()
  cs <- ck_cases()$sequential
  ck <- file.path(dir, "s.ck")
  m <- cs$fit(cs$build(), 2L, rs_callbacks(ck))
  ck_free(m)

  expect_error(cs$fit(cs$build(), 2L, rs_callbacks(ck), resume = ck),
               "at epoch 2; 'epochs' \\(2\\) is the total")
  expect_error(cs$fit(cs$build(), 4L, rs_callbacks(ck)[1:2], resume = ck),
               "written by a fit with 4 callback\\(s\\), this one has 2")
  expect_error(cs$fit(cs$build(), 4L, rs_callbacks(ck), resume = file.path(dir, "nope")),
               "does not exist")
  plain <- file.path(dir, "plain.g")
  writeBin(ggml_serialize_model(cs$build()), plain)
  expect_error(cs$fit(cs$build(), 4L, rs_callbacks(ck), resume = plain),
               "is a model file, not a checkpoint")
  # another architecture
  other <- ck_cases()$multi_input
  expect_error(other$fit(other$build(), 4L, rs_callbacks(ck), resume = ck),
               "ggml_copy_weights")
})

test_that("a checkpoint without optimizer state resumes with a warning", {
  ggml_set_n_threads(2L)
  dir <- withr::local_tempdir()
  cs <- ck_cases()$sequential
  ck <- file.path(dir, "no-opt.ck")
  cbs <- function() list(ggml_callback_model_checkpoint(ck, save_optimizer = FALSE,
                                                         verbose = FALSE))
  m <- cs$fit(cs$build(), 2L, cbs())
  ck_free(m)
  expect_warning(m <- cs$fit(cs$build(), 3L, cbs(), resume = ck),
                 "no optimizer state")
  expect_identical(m$history$epochs, 1:3)
  ck_free(m)
})

test_that("the shuffle RNG state and dataset permutation round-trip through C", {
  ds <- ggml_opt_dataset_init(GGML_TYPE_F32, GGML_TYPE_F32, 2L, 1L, 10L, 1L)
  on.exit(ggml_opt_dataset_free(ds))
  p <- c(3, 1, 2, 4:10)
  .Call("R_ggml_opt_dataset_set_permutation", ds, p, PACKAGE = "ggmlR")
  expect_identical(.Call("R_ggml_opt_dataset_permutation", ds, PACKAGE = "ggmlR"), p)
  expect_error(.Call("R_ggml_opt_dataset_set_permutation", ds, c(1, 1, 2:9), PACKAGE = "ggmlR"),
               "not a permutation")
  expect_error(.Call("R_ggml_opt_dataset_set_permutation", ds, 1:9, PACKAGE = "ggmlR"),
               "not a permutation")
  expect_error(.Call("R_ggml_opt_dataset_set_permutation", ds, c(0, 2:10), PACKAGE = "ggmlR"),
               "element 1 is not an index")
})
