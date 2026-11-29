# The shared tabular core (.ggmlr_tab_fit / .ggmlr_tab_predict, R/tabular_core.R)
# behind the parsnip "ggml" engines and the mlr3 learners.

tab_data <- function(n = 120L) {
  set.seed(4L)
  x <- data.frame(a = rnorm(n), b = rnorm(n), c = runif(n))
  y <- factor(ifelse(x$a + 0.5 * x$b > 0, "yes", "no"), levels = c("no", "yes"))
  list(x = x, y = y, yr = 2 * x$a - x$b + rnorm(n, sd = 0.1))
}

test_that("core fit/predict: classification and regression contracts", {
  d <- tab_data()
  spec <- list(hidden_layers = 8L, epochs = 30L, dropout = 0, seed = 1L,
               backend = "cpu", learning_rate = 0.05)
  m <- ggmlR:::.ggmlr_tab_fit(d$x, d$y, "classification", spec = spec)
  expect_s3_class(m, "ggmlr_tab_model")
  expect_identical(m$class_names, c("no", "yes"))
  expect_identical(m$feature_names, c("a", "b", "c"))
  p <- ggmlR:::.ggmlr_tab_predict(m, d$x)
  expect_equal(dim(p), c(nrow(d$x), 2L))
  expect_identical(colnames(p), c("no", "yes"))
  expect_equal(unname(rowSums(p)), rep(1, nrow(d$x)), tolerance = 1e-5)
  expect_gt(mean(c("no", "yes")[max.col(p)] == d$y), 0.85)

  # extra columns (e.g. the outcome, as augment() passes) are dropped
  p2 <- ggmlR:::.ggmlr_tab_predict(m, cbind(d$x, y = d$y))
  expect_equal(p2, p)

  r <- ggmlR:::.ggmlr_tab_fit(d$x, d$yr, "regression", spec = spec)
  pr <- ggmlR:::.ggmlr_tab_predict(r, d$x)
  expect_true(is.numeric(pr) && is.null(dim(pr)) && length(pr) == nrow(d$x))
  expect_lt(mean((pr - d$yr)^2), var(d$yr))
})

test_that("core refuses what it cannot honour", {
  d <- tab_data()
  xf <- d$x; xf$f <- factor(sample(letters[1:3], nrow(xf), TRUE))
  expect_error(ggmlR:::.ggmlr_tab_fit(xf, d$y, "classification",
                                      spec = list(epochs = 1L, backend = "cpu")),
               "factor predictors are not supported yet")
})

test_that("mlr3: learning_rate now changes training on the ggml path", {
  skip_if_not_installed("mlr3")
  d <- tab_data()
  task <- mlr3::as_task_classif(cbind(d$x, y = d$y), target = "y")
  final_loss <- function(lr) {
    l <- mlr3::lrn("classif.ggml", hidden_layers = 8L, epochs = 10L,
                   dropout = 0, seed = 1L, backend = "cpu", learning_rate = lr)
    l$train(task)
    tail(l$model$model$history$train_loss, 1L)
  }
  slow <- final_loss(1e-7)
  fast <- final_loss(0.05)
  expect_lt(fast, slow - 0.05)
})

test_that("mlr3: a finite max_grad_norm reaches the ggml model and trains", {
  skip_if_not_installed("mlr3")
  d <- tab_data()
  task <- mlr3::as_task_classif(cbind(d$x, y = d$y), target = "y")
  l <- mlr3::lrn("classif.ggml", epochs = 3L, backend = "cpu", max_grad_norm = 1,
                 seed = 1L)
  l$train(task)
  expect_identical(l$model$model$compilation$max_grad_norm, 1)
  expect_true(all(is.finite(l$model$model$history$train_loss)))
})

test_that("parsnip and mlr3 give the same model for the same settings", {
  skip_if_not_installed("mlr3")
  skip_if_not_installed("parsnip")
  d <- tab_data()
  df <- cbind(d$x, y = d$y)

  pf <- parsnip::fit(
    parsnip::set_engine(parsnip::mlp(mode = "classification", hidden_units = 8L,
                                     epochs = 15L, learn_rate = 0.02, dropout = 0),
                        "ggml", seed = 3L, backend = "cpu"),
    y ~ a + b + c, data = df)
  pp <- predict(pf, df, type = "prob")

  task <- mlr3::as_task_classif(df, target = "y")
  l <- mlr3::lrn("classif.ggml", hidden_layers = 8L, epochs = 15L,
                 learning_rate = 0.02, dropout = 0, seed = 3L, backend = "cpu",
                 predict_type = "prob")
  l$train(task)
  lp <- l$predict(task)$prob

  expect_equal(unname(as.matrix(pp)), unname(lp[, c("no", "yes")]),
               tolerance = 1e-5)
})
