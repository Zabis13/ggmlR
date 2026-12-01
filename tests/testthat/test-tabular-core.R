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

# Factor predictors (stage 2b): a strong per-level effect plus a numeric one.
tab_fac_data <- function(n = 400L, L = 12L) {
  set.seed(7L)
  lev    <- sprintf("L%02d", seq_len(L))
  effect <- setNames(seq(-3, 3, length.out = L)[sample.int(L)], lev)
  f      <- factor(sample(lev, n, replace = TRUE), levels = lev)
  x1     <- rnorm(n)
  yr     <- effect[as.character(f)] + 0.5 * x1 + rnorm(n, sd = 0.05)
  list(x = data.frame(f = f, x1 = x1), yr = unname(yr),
       y = factor(ifelse(yr > 0, "pos", "neg"), levels = c("neg", "pos")))
}

tab_backends <- function() {
  ok <- tryCatch(isTRUE(ggml_vulkan_available()) && ggml_vulkan_device_count() > 0,
                 error = function(e) FALSE)
  c("cpu", if (ok) "vulkan")
}

test_that("factor layout: codes, sizes, embed_dim, unknown levels", {
  x <- data.frame(n = c(1.5, 2, 3), f = factor(c("b", "a", NA), levels = c("a", "b", "c")),
                  s = c("u", "v", "u"), stringsAsFactors = FALSE)
  spec <- ggmlR:::.ggmlr_tab_spec(list())
  fi <- ggmlR:::.ggmlr_tab_factor_info(x, spec)
  expect_identical(fi$num, "n")
  expect_identical(fi$fac, c("f", "s"))
  expect_identical(fi$levels$s, c("u", "v"))            # character -> sorted levels
  # "c" is a declared level with no training row: no table row, it codes as 0
  expect_identical(fi$levels$f, c("a", "b"))
  expect_identical(fi$cards, c(f = 3L, s = 3L))
  expect_identical(fi$dims, c(f = 1L, s = 1L))           # ceiling(levels / 2)

  xm <- ggmlR:::.ggmlr_tab_x(x, names(x), fi)
  expect_identical(colnames(xm), c("n", "f", "s"))       # numbers first
  expect_equal(unname(xm[, "f"]), c(2, 1, 0))            # NA -> 0
  expect_equal(unname(xm[, "s"]), c(1, 2, 1))

  # unseen levels -> 0 with one warning; a single row keeps its shape
  nd <- data.frame(n = 0, f = "c", s = "w")
  expect_warning(x1 <- ggmlR:::.ggmlr_tab_x(nd, names(x), fi), "f \\(1\\), s \\(1\\)")
  expect_equal(unname(x1[1, ]), c(0, 0, 0))

  expect_identical(ggmlR:::.ggmlr_tab_factor_info(
    x, ggmlR:::.ggmlr_tab_spec(list(embed_dim_max = 1L)))$dims, c(f = 1L, s = 1L))
  expect_identical(ggmlR:::.ggmlr_tab_factor_info(
    x, ggmlR:::.ggmlr_tab_spec(list(embed_dim = 3L)))$dims, c(f = 3L, s = 3L))
  expect_identical(ggmlR:::.ggmlr_tab_factor_info(
    x, ggmlR:::.ggmlr_tab_spec(list(embed_dim = c(s = 4L))))$dims, c(f = 1L, s = 4L))
  expect_error(ggmlR:::.ggmlr_tab_factor_info(
    x, ggmlR:::.ggmlr_tab_spec(list(embed_dim = c(n = 2L)))), "not a factor")
  expect_null(ggmlR:::.ggmlr_tab_factor_info(x["n"], spec))
})

for (backend in tab_backends()) {
  test_that(sprintf("[%s] core learns a factor effect through embeddings", backend), {
    d <- tab_fac_data()
    spec <- list(hidden_layers = 16L, epochs = 60L, dropout = 0, seed = 1L,
                 backend = backend, learning_rate = 0.01)

    r <- ggmlR:::.ggmlr_tab_fit(d$x, d$yr, "regression", spec = spec)
    expect_s3_class(r$model, "ggml_functional_model")
    expect_identical(r$feature_names, c("f", "x1"))
    expect_identical(r$tab_factors$cards, c(f = 13L))
    pr <- ggmlR:::.ggmlr_tab_predict(r, d$x)
    expect_lt(mean((pr - d$yr)^2), 0.1 * var(d$yr))

    # column order of new data does not matter; an unseen level predicts finitely
    expect_equal(ggmlR:::.ggmlr_tab_predict(r, d$x[, c("x1", "f")]), pr)
    nd <- data.frame(f = "zzz", x1 = 0)
    expect_warning(pu <- ggmlR:::.ggmlr_tab_predict(r, nd), "f \\(1\\)")
    expect_true(is.finite(pu))

    m <- ggmlR:::.ggmlr_tab_fit(d$x, d$y, "classification", spec = spec)
    p <- ggmlR:::.ggmlr_tab_predict(m, d$x)
    expect_identical(colnames(p), c("neg", "pos"))
    expect_gt(mean(c("neg", "pos")[max.col(p)] == d$y), 0.9)
  })
}

test_that("factor models: model_fn gets the layout, autograd path refuses", {
  d <- tab_fac_data(n = 120L)
  seen <- NULL
  mf <- function(task, n_features, n_out, pars) {
    seen <<- list(n_features = n_features, tf = pars$tab_factors)
    inp <- ggml_input(shape = n_features)
    h <- ggmlR:::.ggmlr_tab_features(inp, n_num = 1L, cards = pars$tab_factors$cards,
                                     dims = 3L)
    ggml_model(inp, ggml_layer_dense(h, 1L))
  }
  r <- ggmlR:::.ggmlr_tab_fit(d$x, d$yr, "regression", model_fn = mf,
                              spec = list(epochs = 2L, backend = "cpu", seed = 1L))
  expect_identical(seen$n_features, 2L)
  expect_identical(seen$tf$fac, "f")
  expect_length(ggmlR:::.ggmlr_tab_predict(r, d$x), nrow(d$x))

  agf <- function(task, n_features, n_out, pars) ag_sequential(ag_linear(n_features, n_out))
  expect_error(ggmlR:::.ggmlr_tab_fit(d$x, d$yr, "regression", model_fn = agf,
                                      spec = list(epochs = 1L, backend = "cpu")),
               "factor predictors are not supported by the autograd")
})

test_that("core refuses predictor types it cannot encode", {
  d <- tab_data()
  xd <- d$x; xd$when <- Sys.Date() + seq_len(nrow(xd))
  expect_error(ggmlR:::.ggmlr_tab_fit(xd, d$y, "classification",
                                      spec = list(epochs = 1L, backend = "cpu")),
               "not numeric, logical, factor or character")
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

test_that("weight_type: quantized after fit, once, in the core", {
  d <- tab_data()
  spec <- list(hidden_layers = c(64L, 64L), epochs = 5L, dropout = 0, seed = 1L,
               backend = "cpu")
  r32 <- ggmlR:::.ggmlr_tab_fit(d$x, d$yr, "regression", spec = spec)
  expect_identical(nn_model_weight_type(r32$model), "f32")

  # 3 inputs: the first layer cannot take a 32-block type and stays f32. The
  # engine says so once per session; the flag is reset so test order is moot.
  .ggmlr_state$tab_quant_fallback_warned <- NULL
  on.exit(.ggmlr_state$tab_quant_fallback_warned <- NULL, add = TRUE)
  expect_warning(
    rq <- ggmlR:::.ggmlr_tab_fit(d$x, d$yr, "regression",
                                 spec = c(spec, weight_type = "q8_0")),
    "1 dense layer\\(s\\) stay f32.*multiple of 32.*once per session")
  expect_no_warning(rq4 <- ggmlR:::.ggmlr_tab_fit(d$x, d$yr, "regression",
                                                  spec = c(spec, weight_type = "q4_0")))
  # silent, but the decision is still recorded
  expect_identical(unname(rq4$model$compilation$quant_types), c("f32", "q4_0", "f32"))
  # only the fallback class is muffled: any other warning reaches the user
  local({                                   # the mock ends with this block
    local_mocked_bindings(ggml_quantize_model = function(model, type, ...) {
      warning("unrelated warning")
      model
    })
    expect_warning(ggmlR:::.ggmlr_tab_quantize(r32$model, "q8_0"), "unrelated warning")
  })
  # a direct call warns every time
  expect_warning(ggml_quantize_model(r32$model, "q8_0"), "layer 1 \\(input size 3\\)")
  expect_warning(ggml_quantize_model(r32$model, "q8_0"), "layer 1 \\(input size 3\\)")
  expect_identical(unname(rq$model$compilation$quant_types), c("f32", "q8_0", "f32"))
  p32 <- ggmlR:::.ggmlr_tab_predict(r32, d$x)
  pq  <- ggmlR:::.ggmlr_tab_predict(rq, d$x)
  expect_lt(sqrt(mean((pq - p32)^2)) / sd(p32), 0.03)   # same seed, same fit

  r16 <- ggmlR:::.ggmlr_tab_fit(d$x, d$yr, "regression",
                                spec = c(spec, weight_type = "f16"))
  expect_identical(unname(r16$model$compilation$quant_types), c("f16", "f16", "f32"))

  expect_error(ggmlR:::.ggmlr_tab_fit(d$x, d$yr, "regression",
                                      spec = c(spec, weight_type = "q4_k")),
               "'weight_type' must be one of")
  agf <- function(task, n_features, n_out, pars) ag_sequential(ag_linear(n_features, n_out))
  expect_error(ggmlR:::.ggmlr_tab_fit(d$x, d$yr, "regression", model_fn = agf,
                                      spec = list(epochs = 1L, backend = "cpu",
                                                  weight_type = "f16")),
               "weight_type = \"f16\" is not supported by the autograd")
})
