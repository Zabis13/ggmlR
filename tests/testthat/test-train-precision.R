# ggml_compile(train_precision = ): GGML_PREC_F32 on the training graph's
# multiplies. CPU-only checks; the Vulkan accuracy check lives in
# test-train-precision-vulkan.R (heavy list).

tp_cleanup <- function(model) {
  ggml_backend_sched_free(model$compilation$sched)
  ggml_backend_free(model$compilation$backend)
  if (!is.null(model$compilation$cpu_backend)) {
    ggml_backend_free(model$compilation$cpu_backend)
  }
}

tp_model <- function(train_precision = "default", seed = 1L, units = 16L) {
  set.seed(seed)
  m <- ggml_model_sequential() |>
    ggml_layer_dense(units, activation = "relu") |>
    ggml_layer_dense(2, activation = "softmax")
  m$input_shape <- 4L
  ggml_compile(m, optimizer = "adam", loss = "categorical_crossentropy",
               backend = "cpu", train_precision = train_precision)
}

# Precision mark (op_params[0]) of every MUL_MAT reachable from the outputs.
tp_matmul_precs <- function(gi) {
  g <- ggml_build_forward_expand(gi$ctx_compute, gi$outputs)
  n <- ggml_graph_n_nodes(g)
  precs <- integer(0)
  for (i in seq_len(n) - 1L) {
    node <- ggml_graph_node(g, i)
    if (identical(ggml_op_desc(node), "MUL_MAT"))
      precs <- c(precs, ggml_get_op_params_i32(node, 0L))
  }
  precs
}

test_that("train_precision is validated and stored", {
  expect_error(tp_model("f16"), "should be one of")
  expect_error(tp_model(NA_character_))
  m <- tp_model()
  expect_identical(m$compilation$train_precision, "default")
  tp_cleanup(m)
  m <- tp_model("f32")
  expect_identical(m$compilation$train_precision, "f32")
  tp_cleanup(m)
})

test_that("train_precision survives ggml_save_model / ggml_load_model", {
  m <- tp_model("f32")
  f <- tempfile(fileext = ".rds")
  on.exit(unlink(f), add = TRUE)
  ggml_save_model(m, f)
  m2 <- ggml_load_model(f, backend = "cpu")
  expect_identical(m2$compilation$train_precision, "f32")
  tp_cleanup(m); tp_cleanup(m2)
})

test_that("the marker: count, mark, idempotence, shared nodes once", {
  ctx <- ggml_init(16 * 1024 * 1024, no_alloc = TRUE)
  on.exit(ggml_free(ctx), add = TRUE)
  a  <- ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4)
  b  <- ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 3)
  mm <- ggml_mul_mat(ctx, a, b)
  # mm reached along two paths: still one node.
  y  <- ggml_add(ctx, ggml_relu(ctx, mm), mm)
  mm2 <- ggml_mul_mat(ctx, a, b)

  expect_identical(ggml_get_op_params_i32(mm, 0L), 0L)
  n1 <- .Call("R_ggml_mark_matmul_prec", list(y), 10L, PACKAGE = "ggmlR")
  expect_identical(n1, 1L)
  expect_identical(ggml_get_op_params_i32(mm, 0L), 10L)
  expect_identical(ggml_get_op_params_i32(mm2, 0L), 0L)   # not reachable

  n2 <- .Call("R_ggml_mark_matmul_prec", list(y), 10L, PACKAGE = "ggmlR")
  expect_identical(n2, n1)                                  # nodes, not changes
  n3 <- .Call("R_ggml_mark_matmul_prec", list(y, mm2), 10L, PACKAGE = "ggmlR")
  expect_identical(n3, 2L)
  expect_identical(ggml_get_op_params_i32(mm2, 0L), 10L)
})

test_that("the marker walks a deep chain without recursion", {
  depth <- 20000L
  ctx <- ggml_init((depth + 16) * 1024, no_alloc = TRUE)
  on.exit(ggml_free(ctx), add = TRUE)
  a <- ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4)
  t <- ggml_mul_mat(ctx, a, a)
  bottom <- t
  for (i in seq_len(depth)) t <- ggml_relu(ctx, t)
  expect_identical(.Call("R_ggml_mark_matmul_prec", list(t), 10L,
                         PACKAGE = "ggmlR"), 1L)
  expect_identical(ggml_get_op_params_i32(bottom, 0L), 10L)
})

test_that("training graphs are marked, inference graphs are not", {
  m <- tp_model("f32")
  gi <- ggmlR:::nn_build_graph(m, 16L, training = TRUE)
  expect_true(length(tp_matmul_precs(gi)) >= 2L)
  expect_true(all(tp_matmul_precs(gi) == 10L))
  ggml_free(gi$ctx_compute)

  gi <- ggmlR:::nn_build_graph(m, 16L, training = FALSE)
  expect_true(all(tp_matmul_precs(gi) == 0L))
  ggml_free(gi$ctx_compute)

  m0 <- tp_model("default")
  gi <- ggmlR:::nn_build_graph(m0, 16L, training = TRUE)
  expect_true(all(tp_matmul_precs(gi) == 0L))
  ggml_free(gi$ctx_compute)
  tp_cleanup(m); tp_cleanup(m0)
})

test_that("on the CPU train_precision does not change the result", {
  ggml_set_n_threads(2L)
  set.seed(3)
  x <- matrix(runif(64 * 4), 64, 4)
  y <- matrix(0, 64, 2); y[cbind(1:64, ifelse(rowSums(x) > 2, 1L, 2L))] <- 1
  run <- function(prec) {
    m <- tp_model(prec)
    tr <- ggml_trainer(m, batch_size = 16L)
    for (i in 1:8) {
      idx <- (((i - 1L) %% 4L) * 16L + 1L):(((i - 1L) %% 4L) * 16L + 16L)
      tr$step(x[idx, , drop = FALSE], y[idx, , drop = FALSE])
    }
    w <- lapply(ggmlR:::.weight_tensors(tr$model()), ggml_backend_tensor_get_data)
    tr$free(); tp_cleanup(m)
    w
  }
  expect_identical(run("f32"), run("default"))
})

test_that("a functional model trains with train_precision = 'f32'", {
  ggml_set_n_threads(2L)
  set.seed(4)
  inp <- ggml_input(shape = 4L)
  out <- inp |> ggml_layer_dense(8L, activation = "relu") |>
    ggml_layer_dense(2L, activation = "softmax")
  m <- ggml_model(inputs = inp, outputs = out)
  m <- ggml_compile(m, optimizer = "adam", loss = "categorical_crossentropy",
                    backend = "cpu", train_precision = "f32")
  x <- matrix(runif(32 * 4), 32, 4)
  y <- matrix(0, 32, 2); y[cbind(1:32, ifelse(rowSums(x) > 2, 1L, 2L))] <- 1
  tr <- ggml_trainer(m, batch_size = 16L)
  l <- tr$step(x[1:16, , drop = FALSE], y[1:16, , drop = FALSE])
  expect_true(is.finite(l))
  tr$free()
  tp_cleanup(m)
})
