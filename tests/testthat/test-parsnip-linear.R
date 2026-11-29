# The "ggml" parsnip engine for linear_reg(), logistic_reg() and multinom_reg():
# the parsnip contract (registration, prediction names and row counts, every
# prediction type, factor predictors without an "(Intercept)" column), the
# fitted values against lm() / glm() (iterative fit, so with a tolerance),
# penalty as weight decay, and the refusals (mixture > 0, penalty out of range,
# logistic_reg() on more than two classes).

if (!requireNamespace("parsnip", quietly = TRUE)) {
  testthat::skip("parsnip not available")
}
library(parsnip)

skip_if_no_parsnip_lin <- function() {
  skip_if_not_installed("parsnip")
  skip_if_not_installed("tibble")
  if (!("ggml" %in% parsnip::get_from_env("linear_reg_fit")$engine))
    ggmlR:::make_linear_ggml()
}
has_gpu_pl <- function() ggml_vulkan_available() && ggml_vulkan_device_count() >= 1L

set.seed(5)
N <- 200L
LIN <- data.frame(x1 = rnorm(N), x2 = rnorm(N), x3 = rnorm(N),
                  g  = factor(sample(c("a", "b", "c"), N, replace = TRUE)))
LIN$y <- 1 + 2 * LIN$x1 - LIN$x2 + 0.5 * LIN$x3 +
  c(a = 0, b = 1.5, c = -1)[as.character(LIN$g)] + rnorm(N, sd = 0.3)

# versicolor vs virginica: two classes that overlap (no perfect separation)
IR2 <- droplevels(iris[iris$Species != "setosa", ])
IR2[, 1:4] <- scale(IR2[, 1:4])
IR3 <- iris; IR3[, 1:4] <- scale(IR3[, 1:4])

lin_spec <- function(penalty = 0, backend = "cpu")
  linear_reg(penalty = penalty) |>
    set_engine("ggml", epochs = 400L, learn_rate = 0.05, seed = 1L, backend = backend)

test_that("the engine is registered for all three models", {
  skip_if_no_parsnip_lin()
  expect_true("ggml" %in% show_engines("linear_reg")$engine)
  expect_true("ggml" %in% show_engines("logistic_reg")$engine)
  expect_true("ggml" %in% show_engines("multinom_reg")$engine)
})

test_that("linear_reg: .pred for every row, factor predictor as indicators, close to lm()", {
  skip_if_no_parsnip_lin()
  fit_obj <- fit(lin_spec(), y ~ ., data = LIN)
  eng <- extract_fit_engine(fit_obj)
  expect_s3_class(eng, "ggmlr_parsnip_model")
  expect_equal(eng$n_features, 6L)                 # 3 numeric + 3 indicators, no intercept
  expect_false("(Intercept)" %in% eng$feature_names)
  pr <- predict(fit_obj, new_data = LIN)
  expect_s3_class(pr, "tbl_df")
  expect_identical(names(pr), ".pred")
  expect_equal(nrow(pr), N)
  ref <- unname(predict(lm(y ~ ., data = LIN)))
  expect_lt(max(abs(pr$.pred - ref)), 0.15)
  # a subset of rows (new data with a factor level missing) predicts too
  pr5 <- predict(fit_obj, new_data = LIN[LIN$g != "c", ][1:5, ])
  expect_equal(nrow(pr5), 5L)
})

test_that("linear_reg: penalty shrinks the fit (weight decay)", {
  skip_if_no_parsnip_lin()
  p0 <- predict(fit(lin_spec(0), y ~ ., data = LIN), new_data = LIN)$.pred
  p1 <- predict(fit(lin_spec(0.3), y ~ ., data = LIN), new_data = LIN)$.pred
  expect_lt(sd(p1), sd(p0))
})

test_that("logistic_reg: .pred_class and .pred_{level}, probabilities close to glm()", {
  skip_if_no_parsnip_lin()
  spec <- logistic_reg() |>
    set_engine("ggml", epochs = 400L, learn_rate = 0.05, seed = 1L, backend = "cpu")
  fit_obj <- fit(spec, Species ~ ., data = IR2)
  cls <- predict(fit_obj, new_data = IR2, type = "class")
  prb <- predict(fit_obj, new_data = IR2, type = "prob")
  expect_identical(names(cls), ".pred_class")
  expect_identical(levels(cls$.pred_class), levels(IR2$Species))
  expect_identical(names(prb), paste0(".pred_", levels(IR2$Species)))
  expect_equal(nrow(prb), nrow(IR2))
  expect_equal(rowSums(prb), rep(1, nrow(IR2)), tolerance = 1e-5)
  g <- suppressWarnings(glm(Species ~ ., data = IR2, family = binomial()))
  ref <- unname(predict(g, type = "response"))      # P(second level)
  expect_lt(max(abs(prb[[2]] - ref)), 0.05)
})

test_that("multinom_reg: three classes, probabilities sum to 1, accurate", {
  skip_if_no_parsnip_lin()
  spec <- multinom_reg() |>
    set_engine("ggml", epochs = 300L, learn_rate = 0.05, seed = 1L, backend = "cpu")
  fit_obj <- fit(spec, Species ~ ., data = IR3)
  prb <- predict(fit_obj, new_data = IR3, type = "prob")
  cls <- predict(fit_obj, new_data = IR3)
  expect_identical(names(prb), paste0(".pred_", levels(iris$Species)))
  expect_equal(rowSums(prb), rep(1, 150), tolerance = 1e-5)
  expect_gt(mean(cls$.pred_class == iris$Species), 0.9)
})

test_that("refusals: mixture > 0, penalty out of range, logistic_reg on three classes", {
  skip_if_no_parsnip_lin()
  expect_error(fit(linear_reg(penalty = 0.1, mixture = 0.5) |> set_engine("ggml"),
                   y ~ ., data = LIN), "only an L2 penalty")
  expect_error(fit(multinom_reg(penalty = 0, mixture = 1) |> set_engine("ggml"),
                   Species ~ ., data = IR3), "only an L2 penalty")
  expect_error(fit(linear_reg(penalty = 2) |> set_engine("ggml"), y ~ ., data = LIN),
               "penalty must be one number in \\[0, 1\\]")
  # Older parsnip only warns about a non-binary outcome and the engine then
  # refuses; newer parsnip aborts in check_outcome_levels() before the engine
  # runs. Either way the three-class fit must be refused.
  suppressWarnings(
    expect_error(fit(logistic_reg() |> set_engine("ggml"), Species ~ ., data = IR3),
                 "two-class|binary|3 classes|levels"))
})

test_that("penalty and mixture are tunable through dials", {
  skip_if_no_parsnip_lin()
  skip_if_not_installed("dials")
  tn <- generics::tunable(linear_reg() |> set_engine("ggml"))
  expect_setequal(tn$name, c("penalty", "mixture"))
})

test_that("linear_reg on Vulkan is close to lm() as well", {
  skip_if_no_parsnip_lin()
  skip_if_not(has_gpu_pl(), "no Vulkan device")
  pr <- predict(fit(lin_spec(backend = "vulkan"), y ~ ., data = LIN), new_data = LIN)$.pred
  ref <- unname(predict(lm(y ~ ., data = LIN)))
  expect_lt(max(abs(pr - ref)), 0.15)
})
