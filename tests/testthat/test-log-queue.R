test_that("worker output is deferred and the oldest records are evicted", {
  probe <- getNativeSymbolInfo("R_ggml_log_probe", PACKAGE = "ggmlR")
  drain <- getNativeSymbolInfo("R_ggml_log_drain", PACKAGE = "ggmlR")
  # Bypass the namespace's automatic flush to observe the two phases.
  before <- capture.output(invisible(base::.Call(probe, 259L)))
  expect_length(before, 0L)
  messages <- capture.output({
    output <- capture.output(invisible(base::.Call(drain)))
  }, type = "message")
  expect_identical(output, paste("worker", 4:259))
  expect_match(paste(messages, collapse = "\n"), "dropped 3 background log messages")
  expect_length(capture.output(invisible(base::.Call(drain))), 0L)
})

test_that("the package flushes on return from a native call", {
  call <- get(".Call", asNamespace("ggmlR"), inherits = FALSE)
  expect_identical(capture.output(invisible(call("R_ggml_log_probe", 2L,
                                                 PACKAGE = "ggmlR"))),
                   c("worker 1", "worker 2"))
})

test_that("a worker wakes the global loop without another package call", {
  output <- capture.output({
    invisible(base::.Call("R_ggml_log_probe", 1L, PACKAGE = "ggmlR"))
    until <- Sys.time() + 2
    while (Sys.time() < until) {
      if (later::run_now(timeoutSecs = 0.1, loop = later::global_loop())) break
    }
  })
  expect_identical(output, "worker 1")
})
