# broom (tidy / glance / augment) methods for fitted parsnip "ggml" models.
# Run on the CPU backend; structure/shape checks only, no GPU dependence.

skip_if_no_parsnip <- function() {
  skip_if_not_installed("parsnip")
  skip_if_not_installed("tibble")
}

fit_classif <- function() {
  spec <- parsnip::mlp(hidden_units = c(16L), epochs = 3L, dropout = 0.1) |>
    parsnip::set_engine("ggml", batch_size = 10L, backend = "cpu", seed = 1L) |>
    parsnip::set_mode("classification")
  parsnip::extract_fit_engine(parsnip::fit(spec, Species ~ ., data = iris))
}

fit_regr <- function() {
  spec <- parsnip::mlp(hidden_units = c(16L), epochs = 3L) |>
    parsnip::set_engine("ggml", batch_size = 8L, backend = "cpu", seed = 1L) |>
    parsnip::set_mode("regression")
  parsnip::extract_fit_engine(parsnip::fit(spec, mpg ~ ., data = mtcars))
}

# ── tidy() ───────────────────────────────────────────────────────────────────

test_that("tidy() returns one row per layer with expected columns", {
  skip_if_no_parsnip()
  eng <- fit_regr()

  td <- generics::tidy(eng)
  expect_s3_class(td, "tbl_df")
  expect_setequal(
    names(td),
    c("layer", "type", "units", "activation", "output_shape",
      "params", "trainable")
  )
  expect_equal(nrow(td), length(eng$model$layers))
  expect_true(all(td$params >= 0))
  expect_true(is.logical(td$trainable))
})

# ── glance() ─────────────────────────────────────────────────────────────────

test_that("glance() returns a one-row summary with config + fit_time", {
  skip_if_no_parsnip()
  eng <- fit_classif()

  gl <- generics::glance(eng)
  expect_s3_class(gl, "tbl_df")
  expect_equal(nrow(gl), 1L)
  expect_setequal(
    names(gl),
    c("mode", "n_features", "n_layers", "total_params", "optimizer",
      "loss", "backend", "epochs", "fit_time", "final_loss")
  )
  expect_equal(gl$mode, "classification")
  expect_equal(gl$n_features, 4L)          # iris predictors
  expect_equal(gl$backend, "cpu")
  expect_equal(gl$epochs, 3L)
  expect_true(is.finite(gl$fit_time))
  expect_gt(gl$total_params, 0L)
})

# ── augment() ────────────────────────────────────────────────────────────────

test_that("augment() appends .pred_class + per-class probs for classification", {
  skip_if_no_parsnip()
  eng <- fit_classif()

  aug <- generics::augment(eng, iris)
  expect_s3_class(aug, "tbl_df")
  expect_equal(nrow(aug), nrow(iris))
  expect_true(".pred_class" %in% names(aug))
  expect_true(all(paste0(".pred_", levels(iris$Species)) %in% names(aug)))
  # original columns preserved
  expect_true(all(names(iris) %in% names(aug)))
})

test_that("augment() appends .pred for regression", {
  skip_if_no_parsnip()
  eng <- fit_regr()

  aug <- generics::augment(eng, mtcars)
  expect_s3_class(aug, "tbl_df")
  expect_equal(nrow(aug), nrow(mtcars))
  expect_true(".pred" %in% names(aug))
  expect_true(is.numeric(aug$.pred))
})

# ── functional networks (factor predictors, user model_fn) ──────────────────

test_that("tidy()/glance() on a factor model match the weights it holds", {
  skip_if_no_parsnip()
  set.seed(3L)
  df <- data.frame(f = factor(sample(letters[1:7], 80L, TRUE), levels = letters[1:7]),
                   x1 = rnorm(80L))
  df$y <- as.integer(df$f) + df$x1
  spec <- parsnip::mlp(hidden_units = 8L, epochs = 2L, dropout = 0.1) |>
    parsnip::set_engine("ggml", batch_size = 16L, backend = "cpu", seed = 1L) |>
    parsnip::set_mode("regression")
  eng <- parsnip::extract_fit_engine(parsnip::fit(spec, y ~ f + x1, data = df))
  expect_s3_class(eng$model, "ggml_functional_model")

  td <- generics::tidy(eng)
  expect_identical(td$type, c("tab_features", "dense", "dropout", "dense"))
  expect_identical(td$params[1], 4L * 8L)               # (7 levels + 1) x 4 dims
  expect_identical(td$output_shape[1], "(5)")           # 1 numeric + 4 embedding
  expect_identical(td$params[3], 0L)                    # dropout: listed, no weights
  expect_true(is.na(td$units[1]) && is.na(td$activation[1]))

  # independent count: the tensors the trained model actually holds
  held <- sum(vapply(eng$model[["node_weights"]], function(w)
    sum(vapply(w, function(t) as.numeric(ggml_nelements(t)), numeric(1))),
    numeric(1)))
  expect_equal(sum(td$params), held)

  gl <- generics::glance(eng)
  expect_identical(gl$n_layers, nrow(td))
  expect_equal(gl$total_params, held)
})

test_that("tidy() on a functional graph: shared layer once, NA where no units, multi-output", {
  skip_if_no_parsnip()
  x1  <- ggml_input(shape = 3L)
  x2  <- ggml_input(shape = 3L)
  enc <- ggml_dense(4L, activation = "relu")
  a   <- ggml_apply(x1, enc)
  b   <- ggml_apply(x2, enc)                            # shared weights
  s   <- ggml_layer_add(list(a, b))
  cc  <- ggml_layer_concatenate(list(a, b))
  o1  <- ggml_layer_dense(s, 1L)
  o2  <- ggml_layer_dense(cc, 2L)
  m   <- ggml_model(inputs = list(x1, x2), outputs = list(o1, o2))
  eng <- structure(list(model = m, mode = "regression", n_features = 6L),
                   class = c("ggmlr_parsnip_model", "ggmlr_tab_model", "list"))

  td <- generics::tidy(eng)
  expect_false("input" %in% td$type)
  expect_identical(sort(td$type),
                   sort(c("dense", "dense", "add", "concatenate", "dense", "dense")))
  enc_rows <- td[td$type == "dense" & td$output_shape == "(4)", ]
  expect_identical(sort(enc_rows$params), c(0L, 16L))   # 3*4 + 4, counted once
  expect_identical(enc_rows$activation, c("relu", "relu"))
  nw <- td[td$type %in% c("add", "concatenate"), ]
  expect_identical(nw$params, c(0L, 0L))
  expect_true(all(is.na(nw$units)) && all(is.na(nw$activation)))
  expect_true(all(c("(1)", "(2)") %in% td$output_shape))   # both outputs listed
  expect_identical(sum(td$params), 16L + 5L + 18L)

  gl <- generics::glance(eng)
  expect_identical(gl$total_params, 39L)
  expect_identical(gl$n_layers, 6L)
})

test_that("an unknown node type stops the weight count instead of giving 0", {
  expect_error(
    ggmlR:::nn_functional_weight_elements(list(node_type = "bogus", config = list()),
                                          list()),
    "Unknown node_type in weight count: bogus")
})
