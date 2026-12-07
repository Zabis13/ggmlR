# ggml_plumber_api(): the router is called in-process through Plumber$call()
# with a Rook-style request -- no socket, no network.

skip_if_not_installed("plumber")
skip_if_not_installed("jsonlite")

pa_req <- function(method, path, body = "") {
  raw_body <- if (is.raw(body)) body else charToRaw(body)
  req <- new.env()
  req$REQUEST_METHOD <- method
  req$PATH_INFO      <- path
  req$QUERY_STRING   <- ""
  req$CONTENT_TYPE   <- "application/json"
  req$HTTP_CONTENT_TYPE <- "application/json"
  req$CONTENT_LENGTH <- as.character(length(raw_body))
  req$SERVER_NAME    <- "localhost"
  req$SERVER_PORT    <- "8000"
  req$HEADERS        <- c("content-type" = "application/json")
  req$rook.input <- list(read = function(l = -1L) raw_body,
                         rewind = function() invisible(NULL),
                         read_lines = function() rawToChar(raw_body))
  req
}

pa_call <- function(api, method, path, body = "") {
  r <- api$call(pa_req(method, path, body))
  list(status = r$status, body = jsonlite::fromJSON(r$body, simplifyVector = TRUE))
}

pa_post <- function(api, x) pa_call(api, "POST", "/predict",
                                    jsonlite::toJSON(list(x = x), digits = NA))

pa_free <- function(m) {
  cc <- m$compilation
  if (!is.null(cc$buffer))      ggml_backend_buffer_free(cc$buffer)
  if (!is.null(cc$ctx_weights)) ggml_free(cc$ctx_weights)
  if (!is.null(cc$sched))       ggml_backend_sched_free(cc$sched)
  if (!is.null(cc$backend))     ggml_backend_free(cc$backend)
  if (!is.null(cc$cpu_backend)) ggml_backend_free(cc$cpu_backend)
}

pa_seq <- function() {
  set.seed(3L)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(8L, activation = "relu", input_shape = 4L) |>
    ggml_layer_dense(2L)
  ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
}

pa_x <- function(n = 5L, p = 4L) {
  set.seed(4L)
  matrix(round(runif(n * p, -1, 1), 3), n, p)
}

test_that("health, metadata and predict on a sequential model", {
  ggml_set_n_threads(2L)
  m <- pa_seq()
  api <- ggml_plumber_api(m)
  expect_s3_class(api, "Plumber")

  h <- pa_call(api, "GET", "/health")
  expect_identical(h$status, 200L)
  expect_identical(h$body$status, "ok")

  md <- pa_call(api, "GET", "/metadata")$body
  expect_identical(md$inputs$name, "x")
  expect_identical(unlist(md$inputs$shape), 4L)
  expect_identical(md$outputs, "output")
  expect_identical(md$weight_type, "f32")

  x <- pa_x()
  r <- pa_post(api, x)
  expect_identical(r$status, 200L)
  expect_equal(r$body$pred, ggml_predict(m, x), tolerance = 1e-6)
  # a single row
  r1 <- pa_post(api, x[1L, , drop = FALSE])
  expect_identical(r1$status, 200L)
  expect_equal(r1$body$pred, ggml_predict(m, x[1L, , drop = FALSE]), tolerance = 1e-6)
  pa_free(m)
})

test_that("bad requests get 400/413 with a message, before the model", {
  ggml_set_n_threads(2L)
  m <- pa_seq()
  api <- ggml_plumber_api(m, max_rows = 3L, max_body_bytes = 200)
  p <- function(body) pa_call(api, "POST", "/predict", body)
  bad <- function(body, pattern, status = 400L) {
    r <- p(body)
    expect_identical(r$status, status, label = body)
    expect_match(r$body$error, pattern, label = body)
  }
  bad("", "empty request body")
  bad("{x: [[1,2", "invalid JSON")
  bad("[1, 2]", "field \"x\"")
  bad('{"y": [[1,2,3,4]]}', "field \"x\"")
  bad('{"x": [1,2,3,4]}', "array of rows")
  bad('{"x": [[1,2,3,4],[1,2]]}', "array of rows")
  bad('{"x": [["a","b","c","d"]]}', "array of rows")
  bad('{"x": [[1,2,3]]}', "rows have 3 values.*needs 4")
  bad('{"x": [[1,2,null,4]]}', "null or non-finite")
  bad('{"x": []}', "array of rows|no rows")
  bad('{"x": [[1,2,3,4],[1,2,3,4],[1,2,3,4],[1,2,3,4]]}', "4 rows, the limit is 3")
  bad(strrep(" ", 201L), "limit is 200", status = 413L)
  # still serving afterwards
  expect_identical(pa_post(api, pa_x(2L))$status, 200L)
  pa_free(m)
})

test_that("multi-input, multi-output functional model: named fields", {
  ggml_set_n_threads(2L)
  set.seed(5L)
  a <- ggml_input(shape = 3L, name = "a")
  b <- ggml_input(shape = 2L, name = "b")
  h <- ggml_layer_concatenate(list(a, b)) |> ggml_layer_dense(6L, activation = "relu")
  m <- ggml_compile(
    ggml_model(inputs = list(a, b),
               outputs = list(h |> ggml_layer_dense(1L, name = "p"),
                              h |> ggml_layer_dense(2L, name = "q"))),
    optimizer = "adam", loss = "mse", backend = "cpu")
  api <- ggml_plumber_api(m)
  xa <- pa_x(4L, 3L); xb <- pa_x(4L, 2L)
  ref <- ggml_predict(m, list(xa, xb))

  # fields in the other order still map by name
  r <- pa_post(api, list(b = xb, a = xa))
  expect_identical(r$status, 200L)
  expect_identical(names(r$body$pred), c("p", "q"))
  expect_equal(r$body$pred$p, ref$p, tolerance = 1e-6)
  expect_equal(r$body$pred$q, ref$q, tolerance = 1e-6)

  r <- pa_post(api, list(a = xa))
  expect_identical(r$status, 400L)
  expect_match(r$body$error, "exactly the fields \"a\", \"b\"")
  r <- pa_post(api, list(a = xa, b = xb[1:2, ]))
  expect_identical(r$status, 400L)
  expect_match(r$body$error, "different row counts")

  md <- pa_call(api, "GET", "/metadata")$body
  expect_identical(md$inputs$name, c("a", "b"))
  expect_identical(md$outputs, c("p", "q"))
  pa_free(m)
})

test_that("int32 input: whole numbers only, indices inside the vocabulary", {
  ggml_set_n_threads(2L)
  set.seed(6L)
  inp <- ggml_input(shape = 5L, dtype = "int32", name = "tokens")
  out <- inp |> ggml_layer_embedding(vocab_size = 10L, dim = 4L) |>
    ggml_layer_flatten() |> ggml_layer_dense(1L)
  m <- ggml_compile(ggml_model(inputs = inp, outputs = out),
                    optimizer = "adam", loss = "mse", backend = "cpu")
  api <- ggml_plumber_api(m)
  tok <- matrix(c(0L, 1L, 2L, 3L, 9L, 9L, 8L, 7L, 6L, 5L), 2L, byrow = TRUE)

  r <- pa_post(api, tok)
  expect_identical(r$status, 200L)
  expect_equal(r$body$pred, ggml_predict(m, tok), tolerance = 1e-6)

  r <- pa_call(api, "POST", "/predict", '{"x": [[0, 1.5, 2, 3, 4]]}')
  expect_identical(r$status, 400L)
  expect_match(r$body$error, "whole number")
  r <- pa_call(api, "POST", "/predict", '{"x": [[0, 1, 2, 3, 10]]}')
  expect_identical(r$status, 400L)
  expect_match(r$body$error, "out of range")
  pa_free(m)
})

test_that("a multi-dimensional input row is one sample in R column-major order", {
  ggml_set_n_threads(2L)
  set.seed(7L)
  m <- ggml_model_sequential() |>
    ggml_layer_conv_1d(3L, kernel_size = 3L, input_shape = c(8L, 2L)) |>
    ggml_layer_flatten() |>
    ggml_layer_dense(1L)
  m <- ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
  api <- ggml_plumber_api(m)
  x <- array(round(runif(3L * 8L * 2L), 3), c(3L, 8L, 2L))
  rows <- t(apply(x, 1L, as.vector))       # row i = as.vector(x[i, , ])
  r <- pa_post(api, rows)
  expect_identical(r$status, 200L)
  expect_equal(r$body$pred, ggml_predict(m, x), tolerance = 1e-6)
  pa_free(m)
})

test_that("the model can come as bytes or a file; RDS needs trusted = TRUE", {
  ggml_set_n_threads(2L)
  m <- pa_seq()
  x <- pa_x(3L)
  ref <- ggml_predict(m, x)

  api <- ggml_plumber_api(ggml_serialize_model(m), backend = "cpu")
  expect_equal(pa_post(api, x)$body$pred, ref, tolerance = 1e-6)

  f <- tempfile(fileext = ".ggmlr")
  writeBin(ggml_serialize_model(m), f)
  api <- ggml_plumber_api(f, backend = "cpu")
  expect_equal(pa_post(api, x)$body$pred, ref, tolerance = 1e-6)

  rds <- tempfile(fileext = ".rds")
  ggml_save_model(m, rds)
  expect_error(ggml_plumber_api(rds, backend = "cpu"), "trusted = TRUE")
  api <- ggml_plumber_api(rds, backend = "cpu", trusted = TRUE)
  expect_equal(pa_post(api, x)$body$pred, ref, tolerance = 1e-6)

  expect_error(ggml_plumber_api(tempfile()), "does not exist")
  expect_error(ggml_plumber_api(42), "compiled ggmlR model")
  expect_error(ggml_plumber_api(ggml_model_sequential() |>
                                  ggml_layer_dense(1L, input_shape = 2L)),
               "must be compiled")
  unlink(c(f, rds))
  pa_free(m)
})

test_that("token indices are checked in every int32 input, not only the first", {
  ggml_set_n_threads(2L)
  set.seed(8L)
  num <- ggml_input(shape = 2L, name = "num")
  tok <- ggml_input(shape = 3L, dtype = "int32", name = "tok")   # second input
  e <- tok |> ggml_layer_embedding(vocab_size = 6L, dim = 2L) |> ggml_layer_flatten()
  m <- ggml_compile(
    ggml_model(inputs = list(num, tok),
               outputs = ggml_layer_concatenate(list(num, e)) |> ggml_layer_dense(1L)),
    optimizer = "adam", loss = "mse", backend = "cpu")
  api <- ggml_plumber_api(m)
  num_x <- matrix(c(0.5, -1, 2, 0), 2L)
  r <- pa_post(api, list(num = num_x, tok = matrix(c(0L, 5L, 1L, 2L, 3L, 4L), 2L)))
  expect_identical(r$status, 200L)
  r <- pa_post(api, list(num = num_x, tok = matrix(c(0L, 6L, 1L, 2L, 3L, 4L), 2L)))
  expect_identical(r$status, 400L)
  expect_match(r$body$error, "out of range")
  pa_free(m)
})
