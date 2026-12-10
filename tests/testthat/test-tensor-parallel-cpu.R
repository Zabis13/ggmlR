# Tensor / pipeline parallel orchestration, tested on the CPU with the Vulkan
# calls mocked out. The real multi-GPU paths live in
# test-vulkan-tensor-parallel.R (skipped without Vulkan); these cover the
# batch sharding, argument validation and the stage plumbing.

test_that(".ggmlr_batch_shards splits contiguously, earlier shards larger", {
  sh <- ggmlR:::.ggmlr_batch_shards
  expect_equal(sh(7L, 1L), list(1:7))
  expect_equal(sh(8L, 2L), list(1:4, 5:8))
  expect_equal(sh(7L, 3L), list(1:3, 4:5, 6:7))
  expect_equal(sh(2L, 4L), list(1L, 2L))           # empty shards dropped
  expect_equal(unlist(sh(23L, 4L)), 1:23)
})

test_that("ggml_tp_dp_forward validates its arguments", {
  W <- matrix(1, 4, 3)
  expect_error(ggml_tp_dp_forward(W, matrix(1, 2, 3), replicas = 0L),
               "non-empty list")
  expect_error(ggml_tp_dp_forward(W, matrix(1, 2, 3), replicas = list()),
               "non-empty list")
  expect_error(ggml_tp_dp_forward(W, matrix(1, 2, 5), replicas = list(0L)),
               "X has 5 columns but W has 3")
  expect_error(ggml_tp_dp_forward(W, matrix(1, 2, 3), replicas = list(0L),
                                  transport = "carrier-pigeon"))
})

test_that("ggml_tp_dp_forward shards the batch across replica groups", {
  calls <- list()
  testthat::local_mocked_bindings(
    ggml_vulkan_split_mul_mat = function(W, X, device_ids, weights, transport) {
      calls[[length(calls) + 1L]] <<- list(dev = device_ids, rows = nrow(X),
                                           w = weights, tr = transport)
      X %*% t(W)
    },
    .package = "ggmlR")

  set.seed(1)
  W <- matrix(rnorm(5 * 4), 5); X <- matrix(rnorm(7 * 4), 7)
  Y <- ggml_tp_dp_forward(W, X, replicas = list(c(0, 1), c(2, 3)),
                          weights = c(1, 2), transport = "opaque-fd")
  expect_equal(Y, X %*% t(W))
  expect_length(calls, 2L)
  expect_equal(calls[[1]]$dev, 0:1); expect_equal(calls[[2]]$dev, 2:3)
  expect_equal(c(calls[[1]]$rows, calls[[2]]$rows), c(4L, 3L))
  expect_equal(calls[[1]]$w, c(1, 2))
  expect_equal(calls[[1]]$tr, "opaque-fd")

  # fewer rows than replicas: only the non-empty shards run
  calls <- list()
  Y1 <- ggml_tp_dp_forward(W, X[1, , drop = FALSE], replicas = list(0L, 1L))
  expect_equal(Y1, X[1, , drop = FALSE] %*% t(W))
  expect_length(calls, 1L)
  expect_equal(calls[[1]]$tr, "host-staging")
})

test_that("ggml_pp_forward validates stages", {
  expect_error(ggml_pp_forward(list(), 1, 1), "non-empty list")
  expect_error(ggml_pp_forward(NULL, 1, 1), "non-empty list")
})

# Mocks that record the pipeline flow without touching a device.
mock_pp <- function(env, fail_alloc = FALSE) {
  env$log <- character(0)
  env$freed <- 0L
  note <- function(...) env$log <- c(env$log, paste0(...))
  testthat::local_mocked_bindings(
    ggml_vulkan_init = function(dev) { note("init", dev); paste0("be", dev) },
    ggml_init = function(mem, no_alloc) "ctx",
    ggml_new_tensor_1d = function(ctx, type, n) { note("t1d", n); "in1" },
    ggml_new_tensor_2d = function(ctx, type, n0, n1) { note("t2d", n0, "x", n1); "in2" },
    ggml_backend_alloc_ctx_tensors = function(ctx, be) if (fail_alloc) NULL else "buf",
    ggml_backend_tensor_set_data = function(t, x) note("set", t, ":", length(x)),
    ggml_vulkan_stage_handoff = function(src, dst) note("handoff ", src, "->", dst),
    ggml_build_forward_expand = function(ctx, out) out,
    ggml_backend_graph_compute = function(be, g) 0L,
    ggml_backend_tensor_get_data = function(t, n_elements) seq_len(n_elements),
    ggml_backend_free = function(be) { env$freed <- env$freed + 1L; invisible() },
    .package = "ggmlR", .env = parent.frame())
}

test_that("ggml_pp_forward runs stages, hands off once, frees backends", {
  env <- new.env()
  mock_pp(env)
  weights_set <- 0L
  s1 <- list(device = 0L, in_shape = c(4L, 2L),
             build = function(ctx, input) "out1")
  s2 <- list(device = 1L, in_shape = 3L,
             build = function(ctx, input)
               list(output = "out2", set_weights = function() weights_set <<- 1L))
  y <- ggml_pp_forward(list(s1, s2), x = 1:8, out_shape = c(3L, 2L))

  expect_equal(y, 1:6)
  expect_equal(weights_set, 1L)
  expect_true("handoff out1->in1" %in% env$log)
  expect_equal(sum(grepl("^handoff", env$log)), 1L)
  expect_true("t2d4x2" %in% env$log && "t1d3" %in% env$log)
  expect_equal(env$freed, 2L)
})

test_that("ggml_pp_forward rejects bad input shapes and failed allocation", {
  env <- new.env()
  mock_pp(env)
  bad <- list(device = 0L, in_shape = c(2L, 2L, 2L),
              build = function(ctx, input) "o")
  expect_error(ggml_pp_forward(list(bad), 1, 1), "length 1 or 2")
  expect_equal(env$freed, 1L)       # the backend is freed even on error

  env2 <- new.env()
  mock_pp(env2, fail_alloc = TRUE)
  ok <- list(device = 0L, in_shape = 2L, build = function(ctx, input) "o")
  expect_error(ggml_pp_forward(list(ok), 1:2, 2L), "allocation failed on device 0")
})

test_that("ggml_pp_dp_forward validates and gathers replica outputs", {
  expect_error(ggml_pp_dp_forward("nope", matrix(1, 2, 2), list(0L), 2L),
               "must be a function")
  expect_error(ggml_pp_dp_forward(function(d, m) list(), matrix(1, 2, 2),
                                  list(), 2L), "non-empty list")

  seen <- list()
  testthat::local_mocked_bindings(
    ggml_pp_forward = function(stages, x, out_shape, mem_per_stage) {
      seen[[length(seen) + 1L]] <<- list(x = x, shape = out_shape,
                                         dev = stages$dev)
      # identity-ish "model": output column n of sample s = sum of its features
      K <- length(x) / out_shape[2]
      as.numeric(sapply(seq_len(out_shape[2]), function(s) {
        rep(sum(x[((s - 1) * K + 1):(s * K)]), out_shape[1])
      }))
    },
    .package = "ggmlR")

  X <- matrix(1:12, 6, 2)               # 6 samples, 2 features
  Y <- ggml_pp_dp_forward(function(devices, m) list(dev = devices), X,
                          replicas = list(c(0, 1), c(2, 3)), out_ncol = 3L)
  expect_equal(dim(Y), c(6L, 3L))
  expect_equal(unname(Y[, 1]), unname(rowSums(X)))
  expect_length(seen, 2L)
  expect_equal(seen[[1]]$dev, 0:1); expect_equal(seen[[2]]$dev, 2:3)
  expect_equal(seen[[1]]$shape, c(3L, 3L))
  # shard 1 is rows 1..3 transposed to ggml's column-per-sample layout
  expect_equal(seen[[1]]$x, as.numeric(t(X[1:3, ])))
})
