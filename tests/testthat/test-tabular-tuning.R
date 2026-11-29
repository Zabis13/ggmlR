# Stage 1 of the parsnip / mlr3 extension: tunable hyperparameters in the
# shared tabular core -- architecture as numbers, learning-rate schedules,
# early stopping, search spaces.

tt_data <- function(n = 64L) {
  set.seed(5L)
  x <- data.frame(a = rnorm(n), b = rnorm(n))
  list(x = x, y = factor(ifelse(x$a > 0, "p", "n"), levels = c("n", "p")),
       yr = x$a - x$b)
}

# A callback that records the learning rate of both optimizer slots at the
# start of every epoch. Placed after the core's own callbacks, so it sees the
# rate the schedule has just set.
lr_probe <- function() {
  env <- new.env()
  env$adamw <- numeric(0); env$sgd <- numeric(0)
  env$cb <- list(on_epoch_begin = function(epoch, logs, state) {
    lr <- .Call("R_ggml_opt_get_lr", state$lr_ud, PACKAGE = "ggmlR")
    env$adamw <- c(env$adamw, lr[["adamw"]])
    env$sgd   <- c(env$sgd,   lr[["sgd"]])
  })
  env
}

fit_with <- function(spec, probe = NULL) {
  d <- tt_data()
  base <- list(epochs = 6L, batch_size = 16L, dropout = 0, seed = 1L,
               backend = "cpu", hidden_layers = 4L,
               callbacks = if (is.null(probe)) list() else list(probe$cb))
  ggmlR:::.ggmlr_tab_fit(d$x, d$y, "classification",
                         spec = utils::modifyList(base, spec))
}

test_that("architecture: n_layers x units, explicit hidden_layers wins", {
  s <- ggmlR:::.ggmlr_tab_spec
  expect_identical(s(list())$hidden_layers, c(128L, 64L))
  expect_identical(s(list(n_layers = 3L, units = 16L))$hidden_layers, rep(16L, 3L))
  expect_identical(s(list(n_layers = 0L))$hidden_layers, integer(0))
  expect_identical(s(list(n_layers = 2L))$hidden_layers, c(64L, 64L))   # default units
  expect_identical(s(list(hidden_layers = c(8L, 4L), n_layers = 3L))$hidden_layers,
                   c(8L, 4L))
  expect_error(s(list(n_layers = -1L)), "n_layers")

  p <- ggmlR:::.ggmlr_parsnip_spec
  e <- function(...) list2env(list(...))
  expect_identical(s(p(e(hidden_units = 8L)))$hidden_layers, 8L)
  expect_identical(s(p(e(hidden_units = 8L, n_layers = 2L)))$hidden_layers, c(8L, 8L))
  expect_identical(s(p(e(hidden_units = c(32L, 16L))))$hidden_layers, c(32L, 16L))
})

test_that("learning-rate schedules follow their formulas (adam and sgd slots)", {
  e <- 0:5
  cases <- list(
    decay_time = list(spec = list(rate_decay = 0.5),
                      ref  = 0.1 / (1 + 0.5 * e)),
    decay_expo = list(spec = list(rate_decay = 0.3),
                      ref  = 0.1 * exp(-0.3 * e)),
    cyclic     = list(spec = list(rate_largest = 0.4, rate_step_size = 2L),
                      ref  = c(0.1, 0.25, 0.4, 0.25, 0.1, 0.25)),
    step       = list(spec = list(rate_reduction = 0.5, rate_steps = 2L),
                      ref  = 0.1 * 0.5^floor(e / 2)),
    cosine     = list(spec = list(),
                      ref  = 0.5 * 0.1 * (1 + cos(pi * e / 6)))
  )
  for (nm in names(cases)) {
    for (opt in c("adam", "sgd")) {
      pr <- lr_probe()
      suppressMessages(fit_with(c(list(lr_schedule = nm, learning_rate = 0.1,
                                       optimizer = opt), cases[[nm]]$spec), pr))
      # the slot of the active optimizer follows the schedule; both stay equal
      got <- if (opt == "adam") pr$adamw else pr$sgd
      expect_equal(got, cases[[nm]]$ref, tolerance = 1e-6, label = paste(nm, opt))
      expect_equal(pr$adamw, pr$sgd, tolerance = 1e-6, label = paste(nm, opt, "slots"))
    }
  }
})

test_that("the existing ggml_schedule_* callbacks now act on sgd too", {
  pr <- lr_probe()
  d <- tt_data()
  m <- ggml_model_sequential() |> ggml_layer_dense(2L, input_shape = 2L,
                                                   activation = "softmax")
  m <- ggml_compile(m, optimizer = "sgd", loss = "categorical_crossentropy",
                    backend = "cpu")
  y <- cbind(as.numeric(d$y == "n"), as.numeric(d$y == "p"))
  suppressMessages(ggml_fit(m, as.matrix(d$x), y, epochs = 4L, batch_size = 16L,
                            verbose = 0L,
                            callbacks = list(ggml_schedule_step_decay(step_size = 1,
                                                                      gamma = 0.5),
                                             pr$cb)))
  expect_equal(pr$sgd, 1e-3 * 0.5^(0:3), tolerance = 1e-6)
})

test_that("patience wires early stopping on the right metric", {
  # The stopping itself is ggml_callback_early_stopping (test-callbacks.R); a
  # "no improvement" run cannot be forced here, since ggml-opt asserts a
  # positive learning rate and any positive rate may still lower the loss.
  cbs <- ggmlR:::.ggmlr_tab_spec_callbacks(
    ggmlR:::.ggmlr_tab_spec(list(patience = 2L)))
  expect_length(cbs, 1L)
  env <- environment(cbs[[1]]$on_epoch_end)
  expect_identical(env$patience, 2L)
  expect_identical(env$monitor, "train_loss")
  cbs <- ggmlR:::.ggmlr_tab_spec_callbacks(
    ggmlR:::.ggmlr_tab_spec(list(patience = 3L, validation_split = 0.2,
                                 lr_schedule = "cosine")))
  expect_length(cbs, 2L)                          # schedule + early stopping
  expect_identical(environment(cbs[[2]]$on_epoch_end)$monitor, "val_loss")
  expect_length(ggmlR:::.ggmlr_tab_spec_callbacks(ggmlR:::.ggmlr_tab_spec(list())), 0L)

  # and a fit with it runs and stops no later than its epochs
  m <- fit_with(list(epochs = 30L, patience = 2L, learning_rate = 0.05))
  expect_lte(length(m$model$history$train_loss), 30L)
  expect_error(fit_with(list(patience = 0L)), "patience")
})

test_that("parsnip: engine arguments reach the core and are tunable", {
  skip_if_not_installed("parsnip")
  skip_if_not_installed("dials")
  d <- tt_data()
  df <- cbind(d$x, y = d$y)
  spec <- parsnip::mlp(mode = "classification", hidden_units = 6L, epochs = 30L,
                       learn_rate = 0.05, penalty = 0.001) |>
    parsnip::set_engine("ggml", n_layers = 2L, stop_iter = 3L,
                        rate_schedule = "cosine", seed = 1L, backend = "cpu")
  f <- parsnip::fit(spec, y ~ ., data = df)
  m <- f$fit$model
  expect_identical(length(Filter(function(l) l$type == "dense", m$layers)), 3L)  # 2 hidden + out
  expect_identical(m$compilation$weight_decay, 0.001)
  expect_lte(length(m$history$train_loss), 30L)

  nl <- ggml_n_layers()
  expect_s3_class(nl, "quant_param")
  expect_identical(dials::range_get(nl), list(lower = 1L, upper = 4L))

  # engine arguments are registered (hence tunable) only on parsnip >= 1.5.0
  skip_if_not_installed("parsnip", "1.5.0")
  tn <- generics::tunable(
    parsnip::mlp(hidden_units = parsnip::tune(), learn_rate = parsnip::tune(),
                 penalty = parsnip::tune()) |>
      parsnip::set_engine("ggml", n_layers = parsnip::tune(),
                          stop_iter = parsnip::tune(),
                          rate_schedule = parsnip::tune(),
                          batch_size = parsnip::tune()))
  expect_true(all(c("hidden_units", "learn_rate", "penalty", "n_layers",
                    "stop_iter", "rate_schedule", "batch_size") %in% tn$name))
})

test_that("mlr3: stage-1 parameters train, and the default search space applies", {
  skip_if_not_installed("mlr3")
  skip_if_not_installed("paradox")
  d <- tt_data()
  task <- mlr3::as_task_classif(cbind(d$x, y = d$y), target = "y")
  l <- mlr3::lrn("classif.ggml", n_layers = 2L, units = 8L, weight_decay = 1e-3,
                 lr_schedule = "decay_expo", rate_decay = 0.1, patience = 5L,
                 epochs = 20L, seed = 1L, backend = "cpu")
  l$train(task)
  m <- l$model$model
  expect_identical(length(Filter(function(x) x$type == "dense", m$layers)), 3L)
  expect_identical(m$compilation$weight_decay, 1e-3)

  l2 <- mlr3::lrn("classif.ggml")
  l2$param_set$set_values(.values = ggml_search_space())
  ss <- l2$param_set$search_space()
  expect_true(all(c("learning_rate", "weight_decay", "batch_size", "units",
                    "n_layers", "dropout", "optimizer", "lr_schedule") %in% ss$ids()))
})

test_that("the autograd path refuses schedules and early stopping", {
  d <- tt_data()
  ag_fn <- function(task, n_features, n_out, pars)
    ag_sequential(ag_linear(n_features, n_out))
  expect_error(ggmlR:::.ggmlr_tab_fit(d$x, d$y, "classification",
                                      spec = list(epochs = 1L, lr_schedule = "cosine"),
                                      model_fn = ag_fn),
               "lr_schedule and patience")
})

test_that("parsnip: hardsigmoid and hardswish are tunable values and train", {
  skip_if_not_installed("parsnip")
  d <- tt_data()
  df <- cbind(d$x, y = d$y)
  for (act in c("hardsigmoid", "hardswish")) {
    f <- parsnip::fit(
      parsnip::mlp(mode = "classification", hidden_units = 6L, epochs = 10L,
                   activation = act, learn_rate = 0.05) |>
        parsnip::set_engine("ggml", seed = 1L, backend = "cpu"),
      y ~ ., data = df)
    tl <- f$fit$model$history$train_loss
    expect_true(all(is.finite(tl)), label = act)
    expect_lt(tail(tl, 1L), tl[1L], label = act)
  }
})
