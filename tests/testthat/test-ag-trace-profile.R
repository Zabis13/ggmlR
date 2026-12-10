# Diagnostics: ag_trace_data (reads of ag_tensor$data) and
# ag_forward_profile (per-stage forward timings). Both are opt-in and must
# leave state as they found it.

test_that("ag_trace_data toggles, returns previous state, and queries with NA", {
  old <- ggmlR:::ag_trace_data(NA)
  on.exit(ggmlR:::ag_trace_data(old), add = TRUE)

  ggmlR:::ag_trace_data(FALSE)
  expect_false(ggmlR:::ag_trace_data(TRUE))
  expect_true(ggmlR:::ag_trace_data(NA))
  expect_true(ggmlR:::ag_trace_data(FALSE))
  expect_false(ggmlR:::ag_trace_data(NA))
})

test_that("ag_trace_data_report handles the never-enabled and empty cases", {
  tr <- ggmlR:::.ag_trace
  tr$counts <- NULL
  expect_message(r <- ggmlR:::ag_trace_data_report(), "never enabled")
  expect_null(r)

  ggmlR:::ag_trace_data_reset()
  expect_message(r <- ggmlR:::ag_trace_data_report(), "no reads recorded")
  expect_null(r)
})

test_that("traced tensors count reads and stay readable and writable", {
  old <- ggmlR:::ag_trace_data(NA)
  on.exit(ggmlR:::ag_trace_data(old), add = TRUE)

  ggmlR:::ag_trace_data(TRUE)
  ggmlR:::ag_trace_data_reset()
  x <- ag_tensor(matrix(1:4, 2, 2))
  ggmlR:::ag_trace_data(FALSE)

  reader <- function() x$data
  for (i in 1:3) reader()
  expect_equal(x$data, matrix(1:4, 2, 2))

  x$data <- matrix(5:8, 2, 2)
  expect_equal(x$data, matrix(5:8, 2, 2))

  out <- capture.output(df <- ggmlR:::ag_trace_data_report(n = 5))
  expect_s3_class(df, "data.frame")
  expect_true(any(grepl("^reader", df$site)))
  expect_equal(df$reads[grepl("^reader", df$site)], 3L)
  expect_true(any(grepl("TOTAL across", out)))
})

test_that("ag_forward_profile toggles and resets", {
  old <- ggmlR:::ag_forward_profile(NA)
  on.exit({ ggmlR:::ag_forward_profile_reset(); ggmlR:::ag_forward_profile(old) },
          add = TRUE)

  ggmlR:::ag_forward_profile_reset()
  expect_false(ggmlR:::ag_forward_profile(TRUE))
  expect_true(ggmlR:::ag_forward_profile(NA))
  expect_true(ggmlR:::ag_forward_profile(FALSE))
  expect_false(ggmlR:::ag_forward_profile(NA))
})

test_that("ag_forward_profile_report says so when nothing was recorded", {
  ggmlR:::ag_forward_profile_reset()
  expect_output(r <- ggmlR:::ag_forward_profile_report(), "no forward operations")
  expect_null(r)
})

test_that("forward profile accumulates stages and reports shares", {
  on.exit(ggmlR:::ag_forward_profile_reset(), add = TRUE)
  ggmlR:::ag_forward_profile_reset()

  ggmlR:::.ag_fwd_prof_record(c(upload = 2, compute = 6, download = 2), "MUL_MAT")
  ggmlR:::.ag_fwd_prof_record(c(upload = 1, compute = 3), "ADD")
  expect_equal(ggmlR:::.ag_fwd$n, 2L)
  expect_equal(ggmlR:::.ag_fwd$totals[["upload"]], 3)
  expect_equal(ggmlR:::.ag_fwd$totals[["compute"]], 9)
  expect_equal(ggmlR:::.ag_fwd$by_op[["MUL_MAT"]], 10)
  expect_equal(ggmlR:::.ag_fwd$by_op[["ADD"]], 4)

  out <- capture.output(ms <- ggmlR:::ag_forward_profile_report())
  expect_equal(ms[["compute"]], 9)
  expect_true(any(grepl("2 operations", out)))
  expect_true(any(grepl("transfer \\(upload\\+download\\) 35\\.7%", out)))

  ggmlR:::ag_forward_profile_reset()
  expect_equal(ggmlR:::.ag_fwd$n, 0L)
  expect_null(ggmlR:::.ag_fwd$totals)
})
