# bundle / vetiver / pins integration. Pins go to a temporary local board,
# the API is called in-process through Plumber$call() -- no network.

skip_if_not_installed("bundle")
skip_if_not_installed("vetiver")
skip_if_not_installed("pins")
skip_if_not_installed("plumber")
skip_if_not_installed("tibble")
skip_if_not_installed("withr")

# unbundle() takes no arguments: the backend comes from this option. CPU, so
# that predictions can be compared bit for bit with the CPU-trained models.
withr::local_options(ggmlR.bundle_backend = "cpu", .local_envir = teardown_env())

vt_free <- function(m) {
  cc <- m$compilation
  if (!is.null(cc$buffer))      ggml_backend_buffer_free(cc$buffer)
  if (!is.null(cc$ctx_weights)) ggml_free(cc$ctx_weights)
  if (!is.null(cc$sched))       ggml_backend_sched_free(cc$sched)
  if (!is.null(cc$backend))     ggml_backend_free(cc$backend)
  if (!is.null(cc$cpu_backend)) ggml_backend_free(cc$cpu_backend)
}

vt_x <- function(n = 6L, p = 4L, seed = 11L) {
  set.seed(seed)
  matrix(round(runif(n * p, -1, 1), 3), n, p)
}

vt_seq <- function(out = 1L, activation = NULL, loss = "mse") {
  set.seed(12L)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(8L, activation = "relu", input_shape = 4L) |>
    ggml_layer_dense(out, activation = activation)
  m <- ggml_compile(m, optimizer = "adam", loss = loss, backend = "cpu")
  x <- vt_x(32L)
  y <- if (out == 1L) matrix(rowSums(x), ncol = 1L) else
    diag(out)[(seq_len(32L) %% out) + 1L, , drop = FALSE]
  ggml_fit(m, x, y, epochs = 2L, batch_size = 8L, verbose = 0L)
}

vt_req <- function(path, df) {
  body <- charToRaw(as.character(jsonlite::toJSON(df, digits = NA)))
  req <- new.env()
  req$REQUEST_METHOD <- "POST"; req$PATH_INFO <- path; req$QUERY_STRING <- ""
  req$CONTENT_TYPE <- "application/json"; req$HTTP_CONTENT_TYPE <- "application/json"
  req$CONTENT_LENGTH <- as.character(length(body))
  req$SERVER_NAME <- "localhost"; req$SERVER_PORT <- "8000"
  req$HEADERS <- c("content-type" = "application/json")
  req$rook.input <- list(read = function(l = -1L) body,
                         rewind = function() invisible(NULL),
                         read_lines = function() rawToChar(body))
  req
}

vt_post <- function(api, df) {
  r <- api$call(vt_req("/predict", df))
  list(status = r$status, body = jsonlite::fromJSON(r$body, simplifyVector = TRUE))
}

vt_df <- function(x, names = paste0("x", seq_len(ncol(x)))) {
  stats::setNames(as.data.frame(x), names)
}

test_that("bundle -> unbundle gives bit-identical predictions on the CPU", {
  ggml_set_n_threads(2L)
  m <- vt_seq()
  b <- bundle::bundle(m)
  expect_s3_class(b, "bundled_ggml_sequential_model")
  expect_type(b$object, "raw")
  m2 <- bundle::unbundle(b)
  x <- vt_x()
  expect_identical(ggml_predict(m2, x), ggml_predict(m, x))
  vt_free(m); vt_free(m2)

  set.seed(13L)
  inp <- ggml_input(shape = 4L, name = "in1")
  h <- inp |> ggml_layer_dense(6L, activation = "relu")
  f <- ggml_compile(ggml_model(inputs = inp,
                               outputs = list(h |> ggml_layer_dense(1L, name = "a"),
                                              h |> ggml_layer_dense(2L, name = "b"))),
                    optimizer = "adam", loss = "mse", backend = "cpu")
  f2 <- bundle::unbundle(bundle::bundle(f))
  expect_identical(ggml_predict(f2, x), ggml_predict(f, x))
  vt_free(f); vt_free(f2)
})

test_that("bundle refuses custom layers by name, allow_code = TRUE stores them", {
  ggml_set_n_threads(2L)
  mish <- ggml_layer_custom(
    name = "mish",
    forward = function(ctx, x) ggml_mul(ctx, x, ggml_tanh(ctx, ggml_softplus(ctx, x))))
  set.seed(14L)
  inp <- ggml_input(shape = 4L)
  m <- ggml_compile(ggml_model(inputs = inp,
                               outputs = inp |> ggml_layer_dense(5L) |> mish() |>
                                 ggml_layer_dense(1L)),
                    optimizer = "adam", loss = "mse", backend = "cpu")
  expect_error(bundle::bundle(m), "mish.*allow_code = TRUE")
  m2 <- bundle::unbundle(bundle::bundle(m, allow_code = TRUE))
  x <- vt_x()
  expect_identical(ggml_predict(m2, x), ggml_predict(m, x))
  vt_free(m); vt_free(m2)
})

test_that("prototype from input_shape: names, integer vs double, multi-input prefix", {
  ggml_set_n_threads(2L)
  m <- vt_seq()
  p <- vetiver::vetiver_model(m, "reg")$prototype
  expect_identical(names(p), paste0("x", 1:4))
  expect_true(all(vapply(p, is.double, NA)))
  expect_identical(nrow(p), 0L)

  set.seed(15L)
  tok <- ggml_input(shape = 3L, dtype = "int32", name = "tok")
  num <- ggml_input(shape = 2L, name = "num")
  e <- tok |> ggml_layer_embedding(vocab_size = 9L, dim = 2L) |> ggml_layer_flatten()
  f <- ggml_compile(
    ggml_model(inputs = list(tok, num),
               outputs = ggml_layer_concatenate(list(e, num)) |> ggml_layer_dense(1L)),
    optimizer = "adam", loss = "mse", backend = "cpu")
  pf <- vetiver::vetiver_model(f, "mi")$prototype
  expect_identical(names(pf), c("tok_x1", "tok_x2", "tok_x3", "num_x1", "num_x2"))
  expect_identical(vapply(pf, typeof, ""),
                   c(tok_x1 = "integer", tok_x2 = "integer", tok_x3 = "integer",
                     num_x1 = "double", num_x2 = "double"))

  # requests: int32 columns must be whole, indices inside the vocabulary
  api <- vetiver::vetiver_api(plumber::pr(), vetiver::vetiver_model(f, "mi"))
  ok <- data.frame(tok_x1 = c(0L, 8L), tok_x2 = c(1L, 2L), tok_x3 = c(3L, 4L),
                   num_x1 = c(0.5, -1), num_x2 = c(2, 0))
  r <- vt_post(api, ok)
  expect_identical(r$status, 200L)
  ref <- ggml_predict(f, list(as.matrix(ok[1:3]), as.matrix(ok[4:5])))
  expect_equal(r$body$.pred, as.vector(ref), tolerance = 1e-6)
  frac <- ok; frac$tok_x2 <- c(1.5, 2)
  r <- vt_post(api, frac)
  expect_identical(r$status, 400L)
  expect_match(r$body$error, "whole number")
  oob <- ok; oob$tok_x1 <- c(0L, 9L)
  expect_identical(vt_post(api, oob)$status, 400L)
  vt_free(m); vt_free(f)
})

test_that("prototype_data overrides the names and is checked against the shape", {
  ggml_set_n_threads(2L)
  m <- vt_seq()
  pd <- data.frame(a = 1, b = 2, c = 3, d = 4)
  v <- ggml_vetiver_model(m, "reg", prototype_data = pd)
  expect_identical(names(v$prototype), c("a", "b", "c", "d"))
  expect_error(ggml_vetiver_model(m, "reg", prototype_data = pd[1:3]),
               "3 columns, the model takes 4")
  expect_error(ggml_vetiver_model(m, "reg", prototype_data = transform(pd, b = "z")),
               "must be numeric.*b")

  api <- vetiver::vetiver_api(plumber::pr(), v)
  x <- vt_x(5L)
  # columns sent in a different order are matched by name
  df <- vt_df(x, c("a", "b", "c", "d"))[, c("d", "a", "c", "b")]
  r <- vt_post(api, df)
  expect_identical(r$status, 200L)
  expect_identical(nrow(r$body), 5L)
  expect_equal(r$body$.pred, as.vector(ggml_predict(m, x)), tolerance = 1e-6)
  r <- vt_post(api, vt_df(x))                  # x1..x4: wrong names
  expect_identical(r$status, 400L)
  vt_free(m)
})

test_that("pin_write / pin_read round trip on a temporary board", {
  ggml_set_n_threads(2L)
  m <- vt_seq()
  board <- pins::board_temp(versioned = TRUE)
  v <- ggml_vetiver_model(m, "pinned_reg")
  vetiver::vetiver_pin_write(board, v)
  v2 <- vetiver::vetiver_pin_read(board, "pinned_reg")
  expect_true("ggmlR" %in% v2$metadata$required_pkgs)
  expect_identical(names(v2$prototype), paste0("x", 1:4))
  m2 <- bundle::unbundle(v2$model)
  x <- vt_x()
  expect_identical(ggml_predict(m2, x), ggml_predict(m, x))
  vt_free(m); vt_free(m2)
})

test_that("predictions: .pred, .pred_1..k, .pred_<head>[_j], row count and order", {
  ggml_set_n_threads(2L)
  x <- vt_x(7L)
  m1 <- vt_seq(1L)
  r <- vt_post(vetiver::vetiver_api(plumber::pr(), ggml_vetiver_model(m1, "a")), vt_df(x))
  expect_identical(names(r$body), ".pred")
  expect_equal(r$body$.pred, as.vector(ggml_predict(m1, x)), tolerance = 1e-6)

  m3 <- vt_seq(3L)
  r <- vt_post(vetiver::vetiver_api(plumber::pr(), ggml_vetiver_model(m3, "b")), vt_df(x))
  expect_identical(names(r$body), c(".pred_1", ".pred_2", ".pred_3"))
  expect_equal(unname(as.matrix(r$body)), ggml_predict(m3, x), tolerance = 1e-6)

  set.seed(16L)
  inp <- ggml_input(shape = 4L)
  h <- inp |> ggml_layer_dense(6L, activation = "relu")
  f <- ggml_compile(ggml_model(inputs = inp,
                               outputs = list(h |> ggml_layer_dense(1L, name = "price"),
                                              h |> ggml_layer_dense(2L, name = "box"))),
                    optimizer = "adam", loss = "mse", backend = "cpu")
  r <- vt_post(vetiver::vetiver_api(plumber::pr(), ggml_vetiver_model(f, "c")), vt_df(x))
  expect_identical(names(r$body), c(".pred_price", ".pred_box_1", ".pred_box_2"))
  ref <- ggml_predict(f, x)
  expect_equal(r$body$.pred_price, as.vector(ref$price), tolerance = 1e-6)
  expect_equal(cbind(r$body$.pred_box_1, r$body$.pred_box_2), ref$box,
               tolerance = 1e-6, ignore_attr = TRUE)
  expect_identical(nrow(r$body), 7L)
  vt_free(m1); vt_free(m3); vt_free(f)
})

test_that("classification: .pred_class by default, .pred_<level> with type = 'prob'", {
  ggml_set_n_threads(2L)
  lv <- c("setosa", "versicolor", "virginica")
  m <- vt_seq(3L, activation = "softmax", loss = "categorical_crossentropy")
  x <- vt_x(9L)
  p <- ggml_predict(m, x)
  v <- ggml_vetiver_model(m, "cls", class_levels = lv)

  r <- vt_post(vetiver::vetiver_api(plumber::pr(), v), vt_df(x))
  expect_identical(names(r$body), ".pred_class")
  expect_identical(r$body$.pred_class, lv[max.col(p, ties.method = "first")])

  r <- vt_post(vetiver::vetiver_api(plumber::pr(), v, type = "prob"), vt_df(x))
  expect_identical(names(r$body), paste0(".pred_", lv))
  expect_equal(unname(as.matrix(r$body)), p, tolerance = 1e-6)

  expect_error(ggml_vetiver_model(m, "cls", class_levels = c("a", "b")),
               "outputs 3 value\\(s\\).*2 class levels")
  expect_error(vetiver::vetiver_api(plumber::pr(), ggml_vetiver_model(m, "n"),
                                    type = "prob"), "needs class levels")

  # a single sigmoid output is P(second level)
  s <- vt_seq(1L, activation = "sigmoid")
  ps <- as.vector(ggml_predict(s, x))
  vs <- ggml_vetiver_model(s, "bin", class_levels = c("no", "yes"))
  r <- vt_post(vetiver::vetiver_api(plumber::pr(), vs, type = "prob"), vt_df(x))
  expect_equal(r$body$.pred_yes, ps, tolerance = 1e-6)
  expect_equal(r$body$.pred_no, 1 - ps, tolerance = 1e-6)
  vt_free(m); vt_free(s)
})
