# ggml_embed() and its tabular entry points (stage 3 of the parsnip / mlr3
# extension): activations of one layer, rows = observations.

emb_data <- function(n = 60L, p = 4L) {
  set.seed(11L)
  x <- matrix(rnorm(n * p), n, p)
  list(x = x, y = matrix(x[, 1] - 2 * x[, 2] + rnorm(n, sd = 0.1), ncol = 1L))
}

emb_seq_model <- function(d, bn = FALSE) {
  m <- ggml_model_sequential() |>
    ggml_layer_dense(8L, activation = "relu", input_shape = ncol(d$x))
  if (bn) m <- ggml_layer_batch_norm(m)
  m <- m |> ggml_layer_dropout(0.5) |> ggml_layer_dense(1L)
  m <- ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
  ggml_set_seed(1L)
  ggml_fit(m, d$x, d$y, epochs = 5L, batch_size = 20L, verbose = 0L)
}

test_that("sequential: orientation, eval mode, and parity with the ag path", {
  d <- emb_data()
  m <- emb_seq_model(d)

  e <- ggml_embed(m, d$x, layer = "dense_1")
  expect_true(is.matrix(e))
  expect_identical(dim(e), c(nrow(d$x), 8L))              # rows = observations
  expect_identical(colnames(e), paste0("emb_", 1:8))
  expect_true(all(e >= 0))                                # relu output

  # default = the last hidden layer (the dropout after dense_1): in inference
  # mode dropout is off, so it equals dense_1, and repeated calls agree
  expect_equal(ggml_embed(m, d$x), e, tolerance = 1e-6)
  expect_equal(ggml_embed(m, d$x, layer = "dense_1"), e)
  expect_equal(ggml_embed(m, d$x, layer = 1L), e)         # row number of tidy()

  # the same network on the ag path (weights copied by ag_from_nn)
  a <- ag_from_nn(m)
  ea <- ggml_embed(a, d$x, layer = 1L)
  expect_equal(ea, e, tolerance = 1e-4)

  # explicit orientation check on the ag path: relu(x W^T + b)
  W <- ggmlR:::.ag_data(a$layers[[1]]$W)                  # [out, in]
  b <- as.numeric(ggmlR:::.ag_data(a$layers[[1]]$b))
  manual <- pmax(d$x %*% t(W) + matrix(b, nrow(d$x), length(b), byrow = TRUE), 0)
  expect_equal(unname(ea), unname(manual), tolerance = 1e-5)

  # embedding + the rest of the network = predict()
  head_out <- a$layers[[length(a$layers)]]$forward(ag_tensor(t(e)))
  expect_equal(as.numeric(ggmlR:::.ag_data(head_out)),
               as.numeric(ggml_predict(m, d$x)), tolerance = 1e-4)

  # the ag model is left in the mode it was in
  ag_train(a)
  invisible(ggml_embed(a, d$x))
  expect_true(isTRUE(a$training))
})

test_that("batch norm uses running statistics: a row does not depend on its batch", {
  d <- emb_data()
  m <- emb_seq_model(d, bn = TRUE)
  full <- ggml_embed(m, d$x, layer = 2L)                  # after batch_norm
  part <- ggml_embed(m, d$x[1:7, , drop = FALSE], layer = 2L)
  expect_equal(part, full[1:7, , drop = FALSE], tolerance = 1e-5)
})

test_that("functional: only the ancestors of the layer are used", {
  set.seed(2L)
  n  <- 40L
  x1 <- matrix(rnorm(n * 3), n, 3); x2 <- matrix(rnorm(n * 2), n, 2)
  y  <- matrix(x1[, 1] + x2[, 1], ncol = 1L)
  i1 <- ggml_input(shape = 3L); i2 <- ggml_input(shape = 2L)
  h1 <- ggml_layer_dense(i1, 4L, activation = "relu", name = "h1")
  h2 <- ggml_layer_dense(i2, 3L, name = "h2")
  cc <- ggml_layer_concatenate(list(h1, h2), name = "cc")
  out <- ggml_layer_dense(cc, 1L, name = "out")
  m <- ggml_compile(ggml_model(inputs = list(i1, i2), outputs = out),
                    optimizer = "adam", loss = "mse", backend = "cpu")
  m <- ggml_fit(m, list(x1, x2), y, epochs = 2L, batch_size = 10L, verbose = 0L)

  e_all <- ggml_embed(m, list(x1, x2), layer = "h1")
  e_one <- ggml_embed(m, x1, layer = "h1")                # only the input h1 needs
  expect_identical(dim(e_all), c(n, 4L))
  expect_equal(e_one, e_all)
  # changing the other branch's input does not change h1
  expect_equal(ggml_embed(m, list(x1, x2 * 10), layer = "h1"), e_all)

  # default = what the output layer reads (the concatenation): 4 + 3 columns
  expect_identical(ncol(ggml_embed(m, list(x1, x2))), 7L)
})

test_that("layer selection errors list the valid choices", {
  d <- emb_data()
  m <- emb_seq_model(d)
  expect_error(ggml_embed(m, d$x, layer = "nope"),
               "no layer named 'nope'.*valid names: dense_1, dropout_1, dense_2")
  expect_error(ggml_embed(m, d$x, layer = 9L), "not a layer row")
  expect_error(ggml_embed(m, d$x, layer = c("a", "b")), "one layer name or one row")

  a <- ag_sequential(ag_linear(4L, 3L, activation = "relu"), ag_linear(3L, 1L))
  a$layers[[1]]$name <- "same"; a$layers[[2]]$name <- "same"
  expect_error(ggml_embed(a, d$x, layer = "same"), "not unique .*rows 1, 2")
  expect_error(ggml_embed(ag_sequential(ag_linear(4L, 1L)), d$x),
               "single layer")

  i <- ggml_input(shape = 4L)
  o1 <- ggml_layer_dense(i, 1L); o2 <- ggml_layer_dense(i, 2L)
  mf <- ggml_model(inputs = i, outputs = list(o1, o2))
  expect_error(ggml_embed(mf, d$x), "2 outputs")
})

test_that("parsnip: predict(type = 'raw') returns embeddings, names match tidy()", {
  skip_if_not_installed("parsnip")
  set.seed(7L)
  lev <- sprintf("L%02d", 1:6)
  df <- data.frame(f = factor(sample(lev, 120L, TRUE), levels = lev), x1 = rnorm(120L))
  df$y <- as.integer(df$f) + df$x1
  spec <- parsnip::mlp(mode = "regression", hidden_units = 8L, epochs = 5L,
                       dropout = 0.2) |>
    parsnip::set_engine("ggml", seed = 1L, backend = "cpu")
  fx <- parsnip::fit_xy(spec, x = df[c("f", "x1")], y = df$y)

  e <- predict(fx, df, type = "raw")                      # default: last hidden
  expect_identical(dim(e), c(nrow(df), 8L))

  td <- generics::tidy(parsnip::extract_fit_engine(fx))
  tf <- td$layer[td$type == "tab_features"]
  ef <- predict(fx, df, type = "raw", opts = list(layer = tf))
  expect_identical(ncol(ef), 1L + 3L)                     # x1 + ceiling(6 / 2)
  expect_equal(predict(fx, df, type = "raw", opts = list(layer = 1L)), ef)

  # new data go through the same encoding: an unseen level warns and uses row 0
  # (newer parsnip drops the unseen level itself in prepare_data() -> NA, which
  # the engine also codes as 0; then the warning is hardhat's, not ours)
  has_relevel <- exists("relevel_from_ptype", asNamespace("parsnip"))
  nd <- data.frame(f = factor("zzz"), x1 = 0)
  expect_warning(eu <- predict(fx, nd, type = "raw", opts = list(layer = tf)),
                 if (has_relevel) "Novel level" else "f \\(1\\)")
  expect_equal(unname(eu[1, 2:4]), c(0, 0, 0))            # the zero unknown row
})

test_that("mlr3: $embed() on the ggml and the autograd path", {
  skip_if_not_installed("mlr3")
  d <- emb_data()
  df <- data.frame(d$x, y = d$y[, 1])
  task <- mlr3::as_task_regr(df, target = "y")

  l <- mlr3::lrn("regr.ggml", hidden_layers = c(6L, 5L), epochs = 3L,
                 backend = "cpu", seed = 1L)
  expect_error(l$embed(task), "not been trained")
  l$train(task)
  e <- l$embed(task)
  expect_identical(dim(e), c(task$nrow, 5L))
  expect_identical(dim(l$embed(task, layer = "dense_1")), c(task$nrow, 6L))
  l$marshal()
  expect_error(l$embed(task), "unmarshal")
  l$unmarshal()
  expect_equal(l$embed(task), e)

  la <- mlr3::lrn("regr.ggml", epochs = 2L, backend = "cpu", seed = 1L)
  la$model_fn <- function(task, n_features, n_out, pars)
    ag_sequential(ag_linear(n_features, 4L, activation = "relu"),
                  ag_linear(4L, n_out))
  la$train(task)
  ea <- la$embed(task)
  expect_identical(dim(ea), c(task$nrow, 4L))
  expect_true(all(ea >= 0))
})
