# step_ggml_embed() (recipes) and po("ggml_embed") (mlr3pipelines): an MLP of
# the predictors trained on the outcome, its last hidden layer as new columns.

emb_step_data <- function(n = 160L) {
  set.seed(21L)
  lev <- c("u", "v", "w", "z")
  d <- data.frame(a = rnorm(n), b = rnorm(n), c = rnorm(n),
                  g = factor(sample(lev, n, TRUE), levels = lev))
  d$y <- 2 * d$a - d$b + c(u = -1, v = 0, w = 1, z = 2)[as.character(d$g)] +
    rnorm(n, sd = 0.1)
  d
}

emb_opts <- list(hidden_units = c(16L, 4L), epochs = 60L, learn_rate = 0.01,
                 backend = "cpu", seed = 3L)

test_that("core: width, determinism, no outcome needed, serialization", {
  d  <- emb_step_data()
  x  <- d[c("a", "b", "c", "g")]
  st <- ggmlR:::.ggmlr_embed_fit(x[1:120, ], d$y[1:120], emb_opts)
  expect_identical(st$width, 4L)
  expect_identical(st$n_train, 120L)
  expect_identical(st$mode, "regression")

  e <- ggmlR:::.ggmlr_embed_apply(st, x[121:160, ])
  expect_identical(dim(e), c(40L, 4L))
  expect_identical(colnames(e), paste0("EMB", 1:4))
  expect_equal(ggmlR:::.ggmlr_embed_apply(st, x[121:160, ]), e)   # inference mode

  # same seed -> same network
  st2 <- ggmlR:::.ggmlr_embed_fit(x[1:120, ], d$y[1:120], emb_opts)
  expect_equal(ggmlR:::.ggmlr_embed_apply(st2, x[121:160, ]), e, tolerance = 1e-6)

  # the state survives saveRDS: the network is rebuilt from its marshaled copy
  f <- tempfile(fileext = ".rds"); on.exit(unlink(f), add = TRUE)
  saveRDS(st, f)
  st_r <- readRDS(f)
  expect_false(identical(st_r$cache$owner, ggmlR:::.ggmlr_session))
  expect_equal(ggmlR:::.ggmlr_embed_apply(st_r, x[121:160, ]), e, tolerance = 1e-5)

  expect_error(ggmlR:::.ggmlr_embed_fit(x, NULL, emb_opts), "needs an outcome")
})

test_that("step_ggml_embed: trained on the prep rows only, bake without the outcome", {
  skip_if_not_installed("recipes")
  d  <- emb_step_data()
  tr <- d[1:120, ]; te <- d[121:160, ]
  rec <- recipes::recipe(y ~ ., data = tr) |>
    step_ggml_embed(recipes::all_predictors(), hidden_units = c(16L, 4L),
                    epochs = 60L, learn_rate = 0.01, backend = "cpu", seed = 3L)
  pp <- recipes::prep(rec, training = tr)
  expect_identical(pp$steps[[1]]$res$n_train, nrow(tr))
  expect_identical(pp$steps[[1]]$columns, c("a", "b", "c", "g"))

  b_tr <- recipes::bake(pp, new_data = NULL)
  expect_identical(names(b_tr), c("y", paste0("EMB", 1:4)))
  b_te <- recipes::bake(pp, new_data = te[c("a", "b", "c", "g")])   # no outcome
  expect_identical(dim(b_te), c(nrow(te), 4L))

  # the embeddings carry the signal: a linear model on them predicts new rows
  fit <- stats::lm(y ~ ., data = b_tr)
  pred <- stats::predict(fit, newdata = b_te)
  expect_gt(stats::cor(pred, te$y)^2, 0.8)

  # a prepped recipe survives saveRDS
  f <- tempfile(fileext = ".rds"); on.exit(unlink(f), add = TRUE)
  saveRDS(pp, f)
  expect_equal(recipes::bake(readRDS(f), new_data = te), recipes::bake(pp, new_data = te),
               tolerance = 1e-5)

  expect_identical(generics::tidy(pp, number = 1)$width, rep(4L, 4L))
  expect_setequal(generics::tunable(rec$steps[[1]])$name,
                  c("hidden_units", "epochs", "dropout", "learn_rate"))
})

test_that("step_ggml_embed: classification outcome and the outcome argument", {
  skip_if_not_installed("recipes")
  d <- emb_step_data()
  d$cls <- factor(ifelse(d$y > 0, "pos", "neg"))
  d$y2  <- -d$y
  rec <- recipes::recipe(cls + y + y2 ~ a + b + c + g, data = d)
  expect_error(recipes::prep(rec |> step_ggml_embed(recipes::all_predictors(),
                                                    epochs = 2L, backend = "cpu")),
               "3 outcomes")
  pp <- recipes::prep(rec |> step_ggml_embed(recipes::all_predictors(),
                                              outcome = rlang::quos(cls),
                                              hidden_units = 6L, epochs = 5L,
                                              backend = "cpu"))
  expect_identical(pp$steps[[1]]$res$mode, "classification")
  expect_true(all(paste0("EMB", 1:6) %in% names(recipes::bake(pp, NULL))))
})

test_that("po('ggml_embed') trains on the target, predicts from features only", {
  skip_if_not_installed("mlr3pipelines")
  skip_if_not_installed("mlr3")
  d <- emb_step_data()
  task <- mlr3::as_task_regr(d, target = "y")
  po <- mlr3pipelines::po("ggml_embed", hidden_units = c(16L, 4L), epochs = 30L,
                          backend = "cpu", seed = 3L)
  expect_s3_class(po, "PipeOpGGMLEmbed")
  out <- po$train(list(task$clone()$filter(1:120)))[[1]]
  expect_setequal(out$feature_names, paste0("EMB", 1:4))
  expect_identical(po$state$n_train, 120L)

  pred <- po$predict(list(task$clone()$filter(121:160)))[[1]]
  expect_identical(pred$nrow, 40L)
  expect_equal(unname(as.matrix(pred$data(cols = paste0("EMB", 1:4)))),
               unname(ggmlR:::.ggmlr_embed_apply(po$state, d[121:160, c("a", "b", "c", "g")])))

  gl <- mlr3::as_learner(mlr3pipelines::concat_graphs(
    mlr3pipelines::po("ggml_embed", hidden_units = 4L, epochs = 5L, backend = "cpu",
                      seed = 1L),
    mlr3::lrn("regr.ggml", epochs = 2L, backend = "cpu", seed = 1L)))
  gl$train(task, row_ids = 1:120)
  expect_length(gl$predict(task, row_ids = 121:160)$response, 40L)
})
