# ggml_serialize_model() / ggml_unserialize_model(): round trips, the fixed
# little-endian byte layout, and every damaged or hostile input ending in an R
# error -- never a crash, never code execution in the default mode.

sm_free <- function(m) {
  cc <- m$compilation
  if (!is.null(cc$buffer))      ggml_backend_buffer_free(cc$buffer)
  if (!is.null(cc$ctx_weights)) ggml_free(cc$ctx_weights)
  if (!is.null(cc$sched))       ggml_backend_sched_free(cc$sched)
  if (!is.null(cc$backend))     ggml_backend_free(cc$backend)
  if (!is.null(cc$cpu_backend)) ggml_backend_free(cc$cpu_backend)
}

sm_data <- function(n = 64L, p = 32L) {
  set.seed(2L)
  x <- matrix(runif(n * p), n, p)
  list(x = x, y = matrix(rowSums(x[, 1:4]), ncol = 1L))
}

sm_seq <- function(backend = "cpu") {
  d <- sm_data()
  set.seed(1L)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(32L, activation = "relu", input_shape = 32L) |>
    ggml_layer_dense(1L)
  m <- ggml_compile(m, optimizer = "adam", loss = "mse", backend = backend)
  ggml_fit(m, d$x, d$y, epochs = 2L, batch_size = 16L, verbose = 0L)
}

# A valid blob whose header fields can be edited: offsets of the envelope.
sm_off <- function(blob) {
  vlen <- readBin(blob[21:24], "integer", size = 4L, endian = "little")
  list(plen = 24L + vlen, crc = 24L + vlen + 8L, body = 24L + vlen + 12L)
}

test_that("sequential round trip: same predictions, same bytes twice", {
  ggml_set_n_threads(2L)
  d <- sm_data()
  m <- sm_seq()
  b <- ggml_serialize_model(m)
  expect_type(b, "raw")
  expect_identical(b[1:8], charToRaw("GGMLRMDL"))
  expect_identical(ggml_serialize_model(m), b)          # deterministic
  m2 <- ggml_unserialize_model(b, backend = "cpu")
  expect_identical(ggml_predict(m2, d$x), ggml_predict(m, d$x))
  # and it can go on training
  expect_no_error(ggml_fit(m2, d$x, d$y, epochs = 1L, batch_size = 16L, verbose = 0L))
  sm_free(m); sm_free(m2)
})

test_that("functional multi-output round trip keeps heads and loss weights", {
  ggml_set_n_threads(2L)
  d <- sm_data()
  set.seed(1L)
  inp <- ggml_input(shape = 32L, name = "x")
  t <- inp |> ggml_layer_dense(32L, activation = "relu", name = "trunk")
  m <- ggml_compile(
    ggml_model(inputs = inp,
               outputs = list(t |> ggml_layer_dense(1L, name = "a"),
                              t |> ggml_layer_dense(2L, name = "b"))),
    optimizer = "adam", loss = "mse", loss_weights = c(a = 1, b = 0.5),
    backend = "cpu")
  y <- list(a = d$y, b = cbind(d$y, -d$y))
  m <- ggml_fit(m, d$x, y, epochs = 2L, batch_size = 16L, verbose = 0L)
  m2 <- ggml_unserialize_model(ggml_serialize_model(m), backend = "cpu")
  expect_identical(ggml_predict(m2, d$x), ggml_predict(m, d$x))
  expect_identical(m2$compilation$loss_weights, m$compilation$loss_weights)
  sm_free(m); sm_free(m2)
})

test_that("a quantized model comes back quantized", {
  ggml_set_n_threads(2L)
  d <- sm_data()
  m <- sm_seq()
  q <- ggml_quantize_model(m, "q8_0")
  q2 <- ggml_unserialize_model(ggml_serialize_model(q), backend = "cpu")
  expect_identical(q2$compilation$weight_type, "q8_0")
  expect_identical(ggml_predict(q2, d$x), ggml_predict(q, d$x))
  sm_free(m); sm_free(q2)
})

test_that("a model trained on Vulkan loads on the CPU", {
  skip_if_not(ggml_vulkan_available(), "Vulkan not available")
  skip_if(ggml_vulkan_device_count() == 0, "No Vulkan devices found")
  ggml_set_n_threads(2L)
  d <- sm_data()
  m <- sm_seq(backend = "vulkan")
  b <- ggml_serialize_model(m)
  m2 <- ggml_unserialize_model(b, backend = "cpu")
  expect_identical(m2$compilation$backend_used, "cpu")
  # weights carried exactly: the CPU model serializes to the same bytes
  expect_identical(ggml_serialize_model(m2), b)
  # predictions differ only by Vulkan matmul precision (f16 tiles without
  # GGML_PREC_F32), ~3e-4 absolute on this model
  expect_equal(ggml_predict(m2, d$x), ggml_predict(m, d$x), tolerance = 2e-3)
  sm_free(m); sm_free(m2)
})

test_that("the codec is little-endian on every platform (fixed bytes)", {
  h <- function(s) as.raw(strtoi(strsplit(s, " ")[[1]], 16L))
  bytes <- c(
    h("05 01 00 00 00"),                                  # list, 1 attribute
    h("05 00 00 00"), charToRaw("names"),                 #   "names" =
    h("04 00 00 00 00 00 00 00 00 00 00 00 40"),          #   character, len 2
    h("01 00 00 00"), charToRaw("a"),
    h("01 00 00 00"), charToRaw("b"),
    h("00 00 00 00 00 00 00 40"),                         # list length 2
    h("02 00 00 00 00 00 00 00 00 00 00 F0 3F 01 00 00 00"),  # 1L
    h("03 00 00 00 00 00 00 00 00 00 00 F0 3F"),          # double, len 1
    h("00 00 00 00 00 00 04 40"))                         # 2.5
  expect_identical(ggmlR:::nn_codec_decode(bytes), list(a = 1L, b = 2.5))
  expect_identical(ggmlR:::nn_codec_encode(list(a = 1L, b = 2.5)), bytes)
})

test_that("codec round trip of the value types it carries", {
  v <- list(n = NULL, l = c(TRUE, NA, FALSE), i = c(1L, NA, -7L),
            d = c(pi, NA, -Inf, NaN), s = c("x", NA, "é中"),
            m = matrix(1:6, 2L), k = structure(list(z = 1), class = "foo"),
            e = list())
  expect_identical(ggmlR:::nn_codec_decode(ggmlR:::nn_codec_encode(v)), v)
})

test_that("the encoder refuses what it cannot carry", {
  enc <- ggmlR:::nn_codec_encode
  expect_error(enc(list(f = function() 1)), "type 'closure'")
  expect_error(enc(list(e = new.env())), "type 'environment'")
  expect_error(enc(list(s = as.name("x"))), "type 'symbol'")
  expect_error(enc(list(a = 1, a = 2)), "duplicated name 'a'")
  expect_error(enc(list(a = 1, 2)), "empty or NA names")
  expect_error(enc(structure(1, foo = "bar")), "attribute\\(s\\) 'foo'")
})

test_that("damaged envelopes: R errors, checked before the payload", {
  ggml_set_n_threads(2L)
  m <- sm_seq()
  b <- ggml_serialize_model(m)
  o <- sm_off(b)
  un <- function(x) ggml_unserialize_model(x, backend = "cpu")

  expect_error(un(b[-length(b)]), "truncated")
  expect_error(un(b[1:20]), "bad magic|truncated")
  expect_error(un(c(b, as.raw(0))), "trailing byte")
  bad <- b; bad[o$body + 10L] <- xor(bad[o$body + 10L], as.raw(0xFF))
  expect_error(un(bad), "CRC-32 mismatch")
  big <- b; big[o$plen + 1:8] <- writeBin(1e12, raw(), size = 8L, endian = "little")
  expect_error(un(big), "truncated")
  mag <- b; mag[1] <- as.raw(0x00)
  expect_error(un(mag), "bad magic")
  sch <- b; sch[9:12] <- writeBin(99L, raw(), size = 4L, endian = "little")
  expect_error(un(sch), "schema 99 is newer")
  fmt <- b; fmt[17:20] <- writeBin(999L, raw(), size = 4L, endian = "little")
  expect_error(un(fmt), "model format 999.*newer")
  cdc <- b; cdc[13:16] <- writeBin(7L, raw(), size = 4L, endian = "little")
  expect_error(un(cdc), "unknown codec 7")
  expect_error(un("not raw"), "raw vector")
  expect_error(un(raw(0)), "bad magic")
  sm_free(m)
})

test_that("hostile payloads: R errors, no allocation from claimed lengths", {
  dec <- ggmlR:::nn_codec_decode
  i32 <- function(v) writeBin(as.integer(v), raw(), size = 4L, endian = "little")
  f64 <- function(v) writeBin(as.double(v), raw(), size = 8L, endian = "little")
  hdr <- function(tag) c(as.raw(tag), i32(0L))

  expect_error(dec(as.raw(9L)), "unknown type tag 9")
  # a double vector claiming 1e12 elements with 8 bytes present
  expect_error(dec(c(hdr(3L), f64(1e12), f64(1))), "length 1000000000000 needs")
  expect_error(dec(c(hdr(3L), f64(-1))), "invalid length")
  expect_error(dec(c(hdr(3L), f64(1.5))), "invalid length")
  expect_error(dec(c(hdr(4L), f64(1), i32(2L), as.raw(c(0xC3, 0x28)))),
               "not valid UTF-8")
  expect_error(dec(c(hdr(1L), f64(1), i32(5L))), "logical value")
  expect_error(dec(c(hdr(2L), f64(1), i32(1L), as.raw(0))), "trailing byte")
  # attribute not on the list
  expect_error(dec(c(as.raw(2L), i32(1L), i32(3L), charToRaw("foo"))),
               "attribute 'foo' not allowed")
  # duplicated names
  nm <- c(as.raw(4L), i32(0L), f64(2), i32(1L), charToRaw("a"), i32(1L), charToRaw("a"))
  expect_error(dec(c(as.raw(5L), i32(1L), i32(5L), charToRaw("names"), nm,
                     f64(2), as.raw(0L), as.raw(0L))),
               "duplicated names")
  # nesting deeper than the limit (100): our error, not R's stack overflow,
  # however deep the input claims to go
  for (n in c(101L, 5000L)) {
    deep <- c(rep(list(c(hdr(5L), f64(1))), n), list(as.raw(0L)))
    expect_error(dec(do.call(c, deep)), "nesting deeper than 100")
  }
  ok <- c(rep(list(c(hdr(5L), f64(1))), 100L), list(as.raw(0L)))
  expect_no_error(dec(do.call(c, ok)))
})

test_that("custom layers: named refusal, allow_code + trusted round trip", {
  ggml_set_n_threads(2L)
  d <- sm_data()
  mish <- ggml_layer_custom(
    name = "mish",
    forward = function(ctx, x) ggml_mul(ctx, x, ggml_tanh(ctx, ggml_softplus(ctx, x))))
  set.seed(1L)
  inp <- ggml_input(shape = 32L)
  out <- inp |> ggml_layer_dense(16L) |> mish() |> ggml_layer_dense(1L)
  m <- ggml_compile(ggml_model(inputs = inp, outputs = out),
                    optimizer = "adam", loss = "mse", backend = "cpu")
  m <- ggml_fit(m, d$x, d$y, epochs = 1L, batch_size = 16L, verbose = 0L)

  expect_error(ggml_serialize_model(m), "node 'mish[^']*' \\(custom\\).*R function")
  b <- ggml_serialize_model(m, allow_code = TRUE)
  expect_error(ggml_unserialize_model(b, backend = "cpu"), "trusted = TRUE")
  m2 <- ggml_unserialize_model(b, backend = "cpu", trusted = TRUE)
  expect_identical(ggml_predict(m2, d$x), ggml_predict(m, d$x))
  sm_free(m); sm_free(m2)
})

test_that("a model without functions is written in the safe format even with allow_code", {
  ggml_set_n_threads(2L)
  m <- sm_seq()
  b <- ggml_serialize_model(m, allow_code = TRUE)
  expect_identical(readBin(b[13:16], "integer", size = 4L, endian = "little"), 1L)
  expect_no_error(sm_free(ggml_unserialize_model(b, backend = "cpu")))
  sm_free(m)
})
