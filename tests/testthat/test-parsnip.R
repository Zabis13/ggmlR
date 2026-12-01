# Tests for tidymodels / parsnip integration

if (!requireNamespace("parsnip", quietly = TRUE)) {
  testthat::skip("parsnip not available")
}

# Force attach so the mlr3misc::register_namespace_callback installed in
# ggmlR's .onLoad fires and registers the ggml engine.
library(parsnip)

skip_if_no_parsnip <- function() {
  skip_if_not_installed("parsnip")
  skip_if_not_installed("tibble")
  # Ensure engine is registered (may not happen if ggmlR was loaded before parsnip)
  if (!("ggml" %in% parsnip::get_from_env("mlp_fit")$engine)) {
    ggmlR:::make_mlp_ggml()
  }
}

# ---------------------------------------------------------------------------
# Engine registration
# ---------------------------------------------------------------------------

test_that("ggml engine is registered for mlp in parsnip", {
  skip_if_no_parsnip()
  engines <- parsnip::get_from_env("mlp_fit")
  expect_true("ggml" %in% engines$engine)
})

# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

test_that("parsnip mlp(engine='ggml') classifies iris", {
  skip_if_no_parsnip()
  set.seed(42)

  spec <- parsnip::mlp(
    hidden_units = c(32L, 16L),
    epochs       = 10L,
    dropout      = 0.1
  ) |>
    parsnip::set_engine("ggml", batch_size = 10L) |>
    parsnip::set_mode("classification")

  fit_obj <- parsnip::fit(spec, Species ~ ., data = iris)
  expect_s3_class(fit_obj$fit, "ggmlr_parsnip_model")
  expect_equal(fit_obj$fit$mode, "classification")
  expect_equal(fit_obj$fit$class_names, levels(iris$Species))
})

test_that("parsnip ggml predict type 'class' returns factor tibble", {
  skip_if_no_parsnip()
  set.seed(42)

  spec <- parsnip::mlp(hidden_units = c(16L), epochs = 5L) |>
    parsnip::set_engine("ggml", batch_size = 10L) |>
    parsnip::set_mode("classification")

  fit_obj <- parsnip::fit(spec, Species ~ ., data = iris)
  preds <- predict(fit_obj, new_data = iris)

  expect_s3_class(preds, "tbl_df")
  expect_true(".pred_class" %in% names(preds))
  expect_true(is.factor(preds$.pred_class))
  expect_equal(levels(preds$.pred_class), levels(iris$Species))
  expect_equal(nrow(preds), nrow(iris))
})

test_that("parsnip ggml predict type 'prob' returns probability tibble", {
  skip_if_no_parsnip()
  set.seed(42)

  spec <- parsnip::mlp(hidden_units = c(16L), epochs = 5L) |>
    parsnip::set_engine("ggml", batch_size = 10L) |>
    parsnip::set_mode("classification")

  fit_obj <- parsnip::fit(spec, Species ~ ., data = iris)
  probs <- predict(fit_obj, new_data = iris, type = "prob")

  expect_s3_class(probs, "tbl_df")
  prob_cols <- paste0(".pred_", levels(iris$Species))
  expect_true(all(prob_cols %in% names(probs)))
  expect_equal(nrow(probs), nrow(iris))

  # Probabilities sum to ~1
  row_sums <- rowSums(as.matrix(probs[, prob_cols]))
  expect_true(all(abs(row_sums - 1) < 1e-4))
})

# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------

test_that("parsnip mlp(engine='ggml') does regression on mtcars", {
  skip_if_no_parsnip()
  set.seed(42)

  spec <- parsnip::mlp(
    hidden_units = c(32L, 16L),
    epochs       = 10L
  ) |>
    parsnip::set_engine("ggml", batch_size = 8L) |>
    parsnip::set_mode("regression")

  fit_obj <- parsnip::fit(spec, mpg ~ ., data = mtcars)
  expect_s3_class(fit_obj$fit, "ggmlr_parsnip_model")
  expect_equal(fit_obj$fit$mode, "regression")
})

test_that("parsnip ggml regression predict returns numeric tibble", {
  skip_if_no_parsnip()
  set.seed(42)

  spec <- parsnip::mlp(hidden_units = c(16L), epochs = 5L) |>
    parsnip::set_engine("ggml", batch_size = 8L) |>
    parsnip::set_mode("regression")

  fit_obj <- parsnip::fit(spec, mpg ~ ., data = mtcars)
  preds <- predict(fit_obj, new_data = mtcars)

  expect_s3_class(preds, "tbl_df")
  expect_true(".pred" %in% names(preds))
  expect_equal(nrow(preds), nrow(mtcars))
  expect_true(all(is.finite(preds$.pred)))
})

# ---------------------------------------------------------------------------
# Argument mapping
# ---------------------------------------------------------------------------

test_that("parsnip passes hidden_units as hidden_layers to ggmlR", {
  skip_if_no_parsnip()
  set.seed(42)

  spec <- parsnip::mlp(hidden_units = c(8L, 4L), epochs = 3L) |>
    parsnip::set_engine("ggml", batch_size = 10L) |>
    parsnip::set_mode("classification")

  fit_obj <- parsnip::fit(spec, Species ~ ., data = iris)
  expect_s3_class(fit_obj$fit, "ggmlr_parsnip_model")
})

test_that("parsnip ggml learn_rate is applied without error", {
  skip_if_no_parsnip()
  set.seed(42)

  spec <- parsnip::mlp(
    hidden_units = 16L,
    epochs       = 5L,
    learn_rate   = 0.005
  ) |>
    parsnip::set_engine("ggml", batch_size = 10L) |>
    parsnip::set_mode("classification")

  fit_obj <- parsnip::fit(spec, Species ~ ., data = iris)
  expect_s3_class(fit_obj$fit, "ggmlr_parsnip_model")

  preds <- predict(fit_obj, new_data = iris)
  expect_equal(nrow(preds), nrow(iris))
})

test_that("parsnip ggml backend='gpu' is accepted (converted to vulkan)", {
  skip_if_no_parsnip()
  skip_if_not(ggml_vulkan_available(), "Vulkan not available")
  set.seed(42)

  spec <- parsnip::mlp(hidden_units = 16L, epochs = 3L) |>
    parsnip::set_engine("ggml", batch_size = 10L, backend = "gpu") |>
    parsnip::set_mode("classification")

  expect_no_error(
    fit_obj <- parsnip::fit(spec, Species ~ ., data = iris)
  )
  expect_s3_class(fit_obj$fit, "ggmlr_parsnip_model")
})

# ---------------------------------------------------------------------------
# Contract entry points (called directly, not via parsnip::fit)
# ---------------------------------------------------------------------------

test_that("ggmlr_parsnip_fit_classif() returns a well-formed model object", {
  skip_if_no_parsnip()
  set.seed(42)

  x <- as.matrix(iris[, 1:4]); storage.mode(x) <- "double"
  y <- iris$Species

  fit <- ggmlr_parsnip_fit_classif(
    x, y,
    hidden_layers = c(8L),
    epochs        = 3L,
    batch_size    = 10L,
    backend       = "cpu"
  )

  expect_s3_class(fit, "ggmlr_parsnip_model")
  expect_equal(fit$mode, "classification")
  expect_equal(fit$n_features, 4L)
  expect_equal(fit$class_names, levels(iris$Species))

  preds <- predict(fit, iris[, 1:4], type = "class")
  expect_s3_class(preds, "tbl_df")
  expect_true(is.factor(preds$.pred_class))
  expect_equal(nrow(preds), nrow(iris))

  probs <- predict(fit, iris[, 1:4], type = "prob")
  prob_cols <- paste0(".pred_", levels(iris$Species))
  expect_true(all(prob_cols %in% names(probs)))
  expect_true(all(abs(rowSums(as.matrix(probs[, prob_cols])) - 1) < 1e-4))
})

test_that("ggmlr_parsnip_fit_regr() returns a well-formed model object", {
  skip_if_no_parsnip()
  set.seed(42)

  x <- as.matrix(mtcars[, -1]); storage.mode(x) <- "double"
  y <- mtcars$mpg

  fit <- ggmlr_parsnip_fit_regr(
    x, y,
    hidden_layers = c(8L),
    epochs        = 3L,
    batch_size    = 8L,
    backend       = "cpu"
  )

  expect_s3_class(fit, "ggmlr_parsnip_model")
  expect_equal(fit$mode, "regression")
  expect_equal(fit$n_features, ncol(x))
  expect_null(fit$class_names)

  preds <- predict(fit, mtcars[, -1])
  expect_s3_class(preds, "tbl_df")
  expect_true(".pred" %in% names(preds))
  expect_equal(nrow(preds), nrow(mtcars))
  expect_true(all(is.finite(preds$.pred)))
})

# ---------------------------------------------------------------------------
# hardhat extract_fit_engine() / extract_fit_time()
# ---------------------------------------------------------------------------

test_that("extract_fit_engine() returns the native ggmlR engine object", {
  skip_if_no_parsnip()
  skip_if_not_installed("hardhat")
  set.seed(42)

  spec <- parsnip::mlp(hidden_units = c(16L), epochs = 3L) |>
    parsnip::set_engine("ggml", batch_size = 10L) |>
    parsnip::set_mode("classification")

  fit_obj <- parsnip::fit(spec, Species ~ ., data = iris)

  eng <- hardhat::extract_fit_engine(fit_obj)
  expect_s3_class(eng, "ggmlr_parsnip_model")
  expect_equal(eng$mode, "classification")
  expect_equal(eng$class_names, levels(iris$Species))
  # identical to the stored $fit
  expect_identical(eng, fit_obj$fit)
})

test_that("extract_fit_time() returns a one-row tibble with elapsed time", {
  skip_if_no_parsnip()
  skip_if_not_installed("hardhat")
  set.seed(42)

  spec <- parsnip::mlp(hidden_units = c(16L), epochs = 3L) |>
    parsnip::set_engine("ggml", batch_size = 8L) |>
    parsnip::set_mode("regression")

  fit_obj <- parsnip::fit(spec, mpg ~ ., data = mtcars)

  ft <- hardhat::extract_fit_time(fit_obj)
  expect_s3_class(ft, "tbl_df")
  expect_true(all(c("stage_id", "elapsed") %in% names(ft)))
  expect_equal(nrow(ft), 1L)
  expect_true(is.numeric(ft$elapsed))
  expect_true(is.finite(ft$elapsed) && ft$elapsed >= 0)
})

# Stage 2c: factor predictors reach the core as they are (predictor_indicators
# = "none") and become entity embeddings.
test_that("parsnip mlp: factor predictors train through embeddings", {
  skip_if_not_installed("parsnip")
  set.seed(7L)
  n   <- 400L
  lev <- sprintf("L%02d", 1:12)
  eff <- setNames(seq(-3, 3, length.out = 12L)[sample.int(12L)], lev)
  df  <- data.frame(f = factor(sample(lev, n, TRUE), levels = lev), x1 = rnorm(n))
  df$y  <- unname(eff[as.character(df$f)]) + 0.5 * df$x1 + rnorm(n, sd = 0.05)
  df$yc <- factor(ifelse(df$y > 0, "pos", "neg"), levels = c("neg", "pos"))

  spec <- parsnip::mlp(mode = "regression", hidden_units = 16L, epochs = 60L,
                       learn_rate = 0.01, dropout = 0) |>
    parsnip::set_engine("ggml", seed = 1L, backend = "cpu", embed_dim_max = 3L)
  f <- parsnip::fit(spec, y ~ f + x1, data = df)
  expect_s3_class(f$fit$model, "ggml_functional_model")
  expect_identical(f$fit$tab_factors$dims, c(f = 3L))
  expect_identical(f$fit$n_features, 2L)                 # no indicator columns
  p <- predict(f, df)
  expect_lt(mean((p$.pred - df$y)^2), 0.1 * var(df$y))

  # fit_xy() with a data frame takes the same path
  fx <- parsnip::fit_xy(spec, x = df[c("f", "x1")], y = df$y)
  expect_identical(fx$fit$tab_factors$fac, "f")

  # Engine contract (fit_xy: new data reach the engine as they are): an unseen
  # level is coded 0 ("unknown"), warns once and still predicts.
  # Newer parsnip drops the unseen level itself in prepare_data() (hardhat
  # warning, value -> NA, which the engine also codes as 0) on both paths.
  has_relevel <- exists("relevel_from_ptype", asNamespace("parsnip"))
  nd <- data.frame(f = factor("new"), x1 = 0)
  expect_warning(pu <- predict(fx, nd),
                 if (has_relevel) "Novel level" else "f \\(1\\)")
  expect_true(is.finite(pu$.pred))

  # Formula path: older parsnip rebuilds new data with model.frame(xlev = ...)
  # and refuses the unseen level itself, before the engine runs -- as lm() does.
  if (has_relevel) {
    expect_warning(predict(f, nd), "Novel level")
  } else {
    expect_error(predict(f, nd), "new level")
  }

  cl <- parsnip::mlp(mode = "classification", hidden_units = 16L, epochs = 60L,
                     learn_rate = 0.01, dropout = 0) |>
    parsnip::set_engine("ggml", seed = 1L, backend = "cpu")
  fc <- parsnip::fit(cl, yc ~ f + x1, data = df)
  pc <- predict(fc, df, type = "prob")
  expect_identical(names(pc), c(".pred_neg", ".pred_pos"))
  expect_gt(mean(predict(fc, df)$.pred_class == df$yc), 0.9)
})

test_that("parsnip mlp: embed_dim_max is a tunable engine argument", {
  skip_if_not_installed("parsnip")
  skip_if_not_installed("dials")
  ed <- ggml_embed_dim_max()
  expect_s3_class(ed, "quant_param")
  expect_identical(dials::range_get(ed), list(lower = 2L, upper = 50L))

  skip_if_not_installed("parsnip", "1.5.0")
  tn <- generics::tunable(
    parsnip::mlp() |> parsnip::set_engine("ggml", embed_dim_max = parsnip::tune()))
  expect_true("embed_dim_max" %in% tn$name)
})

# A declared level with no training rows -- e.g. the "new" level that
# recipes::step_novel() adds -- gets no embedding row (it would keep its random
# init): it codes as 0, the zero "unknown" row, exactly like a level never seen.
test_that("parsnip mlp: an empty factor level predicts like an unknown one", {
  skip_if_not_installed("parsnip")
  set.seed(5L)
  lev <- c("a", "b", "c", "new")                        # "new" has no rows
  df  <- data.frame(f = factor(sample(lev[1:3], 150L, TRUE), levels = lev),
                    x1 = rnorm(150L))
  y   <- as.integer(df$f) + df$x1
  spec <- parsnip::mlp(mode = "regression", hidden_units = 8L, epochs = 5L) |>
    parsnip::set_engine("ggml", seed = 1L, backend = "cpu")
  fx <- parsnip::fit_xy(spec, x = df, y = y)

  expect_identical(fx$fit$tab_factors$levels$f, c("a", "b", "c"))
  expect_identical(fx$fit$tab_factors$cards, c(f = 4L))  # 3 levels + unknown row

  expect_warning(p_new <- predict(fx, data.frame(f = factor("new", levels = lev), x1 = 0)),
                 "f \\(1\\)")
  # "zzz" is not in the ptype: newer parsnip drops it itself (hardhat warning)
  has_relevel <- exists("relevel_from_ptype", asNamespace("parsnip"))
  expect_warning(p_unk <- predict(fx, data.frame(f = factor("zzz"), x1 = 0)),
                 if (has_relevel) "Novel level" else "f \\(1\\)")
  p_na  <- predict(fx, data.frame(f = factor(NA, levels = lev), x1 = 0))
  expect_equal(p_new$.pred, p_unk$.pred)
  expect_equal(p_na$.pred, p_unk$.pred)
})

test_that("parsnip mlp: weight_type engine argument quantizes for prediction", {
  skip_if_not_installed("parsnip")
  set.seed(3L)
  df <- data.frame(matrix(rnorm(100L * 32L), 100L, 32L))
  df$y <- rowSums(df[1:4])
  spec <- parsnip::mlp(mode = "regression", hidden_units = 32L, epochs = 5L,
                       dropout = 0) |>
    parsnip::set_engine("ggml", seed = 1L, backend = "cpu", weight_type = "q8_0")
  f <- parsnip::fit(spec, y ~ ., data = df)
  m <- parsnip::extract_fit_engine(f)$model
  expect_identical(m$compilation$weight_type, "q8_0")
  expect_identical(unname(m$compilation$quant_types), c("q8_0", "f32"))
  expect_true(all(is.finite(predict(f, df)$.pred)))
})
