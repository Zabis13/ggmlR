# I32 index data through ggml_backend_tensor_set_data: the NA / whole-number /
# int32-range checks and the double -> int32 conversion run in C in one pass
# (r_i32_index_data). Error texts are compared verbatim, including the
# 1-based position of the first offending element.

i32_with_tensor <- function(n, f) {
  backend <- ggml_backend_cpu_init()
  on.exit(ggml_backend_free(backend))
  ctx <- ggml_init(1024 * 1024, no_alloc = TRUE)
  on.exit(ggml_free(ctx), add = TRUE, after = FALSE)
  t <- ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n)
  buf <- ggml_backend_alloc_ctx_tensors(ctx, backend)
  on.exit(ggml_backend_buffer_free(buf), add = TRUE, after = FALSE)
  f(t)
}

i32_err <- function(t, x) {
  tryCatch({ ggml_backend_tensor_set_data(t, x); NA_character_ },
           error = function(e) conditionMessage(e))
}

test_that("I32: double and integer input give the same values", {
  x <- c(0, 1, -7, 2147483647, -2147483647, 42)
  i32_with_tensor(length(x), function(t) {
    ggml_backend_tensor_set_data(t, x)
    got_d <- ggml_backend_tensor_get_data(t)
    ggml_backend_tensor_set_data(t, as.integer(x))
    expect_identical(ggml_backend_tensor_get_data(t), got_d)
    expect_identical(got_d, as.integer(x))
    ggml_backend_tensor_set_data(t, c(TRUE, FALSE, TRUE, TRUE, FALSE, TRUE))
    expect_identical(ggml_backend_tensor_get_data(t), c(1L, 0L, 1L, 1L, 0L, 1L))
  })
})

test_that("I32: error texts are verbatim, with the first offending element", {
  i32_with_tensor(4L, function(t) {
    expect_identical(i32_err(t, c(1, NA, 3, NaN)),
                     "index data has 2 NA value(s) (element 2)")
    expect_identical(i32_err(t, c(1L, 2L, NA, 4L)),
                     "index data has 1 NA value(s) (element 3)")
    expect_identical(i32_err(t, c(TRUE, NA, FALSE, NA)),
                     "index data has 2 NA value(s) (element 2)")
    expect_identical(i32_err(t, c(1, 2.5, 3, 0.25)),
                     "index data must be whole numbers; found e.g. 2.5 (element 2)")
    expect_identical(i32_err(t, c(0, 1, 2, -0.1)),
                     "index data must be whole numbers; found e.g. -0.1 (element 4)")
    # -2147483648 is NA_INTEGER in R: rejected, not stored as NA
    expect_identical(i32_err(t, c(0, -2147483648, 1, 2)),
                     "index data is outside the 32-bit integer range (element 2)")
    expect_identical(i32_err(t, c(0, 1, 2147483648, 2)),
                     "index data is outside the 32-bit integer range (element 3)")
    expect_identical(i32_err(t, c(0, 1, 2, Inf)),
                     "index data is outside the 32-bit integer range (element 4)")
    expect_identical(i32_err(t, c(-Inf, 1, 2, 3)),
                     "index data is outside the 32-bit integer range (element 1)")
    # priority as before: NA, then fraction, then range
    expect_identical(i32_err(t, c(Inf, 2.5, NA, 1)),
                     "index data has 1 NA value(s) (element 3)")
    expect_identical(i32_err(t, c(Inf, 2.5, 1, 1)),
                     "index data must be whole numbers; found e.g. 2.5 (element 2)")
    expect_identical(i32_err(t, c("1", "2", "3", "4")),
                     "index data must be numeric, got character")
  })
})

test_that("I32: a rejected vector leaves the tensor untouched", {
  i32_with_tensor(4L, function(t) {
    ggml_backend_tensor_set_data(t, 1:4)
    expect_false(is.na(i32_err(t, c(9, 9, 9, 0.5))))
    expect_false(is.na(i32_err(t, c(9L, 9L, 9L, NA))))
    expect_identical(ggml_backend_tensor_get_data(t), 1:4)
  })
})

test_that("I32: an empty vector is a no-op", {
  i32_with_tensor(4L, function(t) {
    ggml_backend_tensor_set_data(t, 1:4)
    expect_silent(ggml_backend_tensor_set_data(t, numeric(0)))
    expect_silent(ggml_backend_tensor_set_data(t, integer(0)))
    expect_identical(ggml_backend_tensor_get_data(t), 1:4)
  })
})

test_that("I32: a large vector converts fully and reports a late element", {
  # Length past 2^22: the position is counted in R_xlen_t and printed as
  # %lld, so an index late in a long vector comes out exact.
  n <- 2^22 + 3
  i32_with_tensor(n, function(t) {
    x <- as.numeric(seq_len(n) %% 1000L)
    ggml_backend_tensor_set_data(t, x)
    got <- ggml_backend_tensor_get_data(t)
    expect_identical(length(got), as.integer(n))
    expect_identical(got[c(1L, n)], as.integer(x[c(1L, n)]))
    x[n] <- 0.5
    expect_identical(i32_err(t, x),
                     sprintf("index data must be whole numbers; found e.g. 0.5 (element %d)",
                             as.integer(n)))
  })
})
