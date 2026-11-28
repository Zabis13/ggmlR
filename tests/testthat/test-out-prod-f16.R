# F16 inputs for the f16 graph backward, stage 1 (Vulkan):
#   * OUT_PROD / OUT_PROD_ROWSUM with an F16 src1 (the forward snapshot) and
#     F32 src0 / dst -- out_prod.comp's SRC1_F16 variants;
#   * SCALE and SUM_ROWS on F16 -- pipelines that existed, now admitted by
#     supports_op.
#
# src1 values are exact in f16 (k / 64, |k| <= 128), so the F16 kernel must
# agree with the F32 computation on the CPU to f32 summation error: a wrong
# stride (elements of 2 bytes read as 4) or a mis-typed load shows as a large
# error, not as f16 rounding.

skip_no_gpu_f16 <- function() {
  skip_if(!ggml_vulkan_available(), "Vulkan not available")
  skip_if(ggml_vulkan_device_count() == 0L, "No Vulkan devices")
}

f16_exact <- function(n) sample(-128:128, n, replace = TRUE) / 64

# One op on one backend; `b_type` is the type of src1 on that backend.
run_op_f16 <- function(use_gpu, op, a_data, b_data, ne_a, ne_b, b_type,
                       transpose_b = FALSE) {
  ctx <- ggml_init(64 * 1024 * 1024)
  on.exit(ggml_free(ctx), add = TRUE)
  ggml_set_no_alloc(ctx, TRUE)
  a <- ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne_a[1], ne_a[2], ne_a[3], ne_a[4])
  b <- if (transpose_b)
    ggml_new_tensor_4d(ctx, b_type, ne_b[2], ne_b[1], ne_b[3], ne_b[4])
  else
    ggml_new_tensor_4d(ctx, b_type, ne_b[1], ne_b[2], ne_b[3], ne_b[4])
  ggml_set_input(a); ggml_set_input(b)
  b_op <- if (transpose_b) ggml_transpose(ctx, b) else b
  out <- switch(op,
    out_prod = ggml_out_prod(ctx, a, b_op),
    rowsum   = ggml_out_prod_rowsum(ctx, a, b_op))
  backend <- if (use_gpu) ggml_vulkan_init(0L) else ggml_backend_cpu_init()
  on.exit(ggml_backend_free(backend), add = TRUE)
  if (!use_gpu) ggml_backend_cpu_set_n_threads(backend, 2L)
  if (use_gpu)
    expect_true(ggml_backend_dev_supports_op(ggml_backend_get_device(backend), out))
  buf <- ggml_backend_alloc_ctx_tensors(ctx, backend)
  ggml_backend_tensor_set_data(a, a_data)
  ggml_backend_tensor_set_data(b, b_data)
  ggml_backend_graph_compute(backend, ggml_build_forward_expand(ctx, out))
  ggml_backend_tensor_get_data(out)
}

check_f16 <- function(op, ne_a, ne_b, transpose_b = FALSE, seed = 51L) {
  set.seed(seed)
  a_data <- rnorm(prod(ne_a))
  b_data <- f16_exact(prod(ne_b))
  ref <- run_op_f16(FALSE, op, a_data, b_data, ne_a, ne_b, GGML_TYPE_F32, transpose_b)
  got <- run_op_f16(TRUE,  op, a_data, b_data, ne_a, ne_b, GGML_TYPE_F16, transpose_b)
  info <- sprintf("%s a=%s b=%s%s", op, paste(ne_a, collapse = "x"),
                  paste(ne_b, collapse = "x"), if (transpose_b) " transposed" else "")
  expect_equal(length(got), length(ref), info = info)
  expect_lt(max(abs(got - ref)), 1e-4 * max(1, max(abs(ref))), label = info)
  expect_gt(max(abs(ref)), 1e-6)
}

test_that("out_prod with an F16 src1: tile edges, short and long K", {
  skip_no_gpu_f16()
  # ne_a = c(ne0, K, ne2, ne3), ne_b = c(ne1, K, ne2, ne3)
  check_f16("out_prod", c(5, 3, 1, 1),    c(4, 3, 1, 1))     # tiny, K < TK
  check_f16("out_prod", c(33, 40, 1, 1),  c(65, 40, 1, 1))   # past tile edges
  check_f16("out_prod", c(64, 2048, 1, 1), c(31, 2048, 1, 1)) # long K
  check_f16("out_prod", c(17, 9, 1, 1),   c(1, 9, 1, 1))     # ne1 == 1: N1 variant
})

test_that("out_prod with an F16 src1: transposed src1 and broadcast", {
  skip_no_gpu_f16()
  check_f16("out_prod", c(33, 21, 1, 1), c(18, 21, 1, 1), transpose_b = TRUE)
  check_f16("out_prod", c(16, 12, 2, 1), c(10, 12, 4, 1))    # dims-2 broadcast
  check_f16("out_prod", c(8, 7, 1, 2),  c(9, 7, 3, 2))
})

test_that("out_prod_rowsum with an F16 src1", {
  skip_no_gpu_f16()
  check_f16("rowsum", c(5, 3, 1, 1),   c(4, 3, 1, 1))
  check_f16("rowsum", c(33, 70, 1, 1), c(45, 70, 1, 1))
  check_f16("rowsum", c(20, 33, 1, 1), c(12, 33, 1, 1), transpose_b = TRUE)
})

# SCALE / SUM_ROWS on F16: GPU F16 against the R value of the f16-exact input.
run_unary_f16 <- function(op, x_data, ne) {
  ctx <- ggml_init(16 * 1024 * 1024)
  on.exit(ggml_free(ctx), add = TRUE)
  ggml_set_no_alloc(ctx, TRUE)
  x <- ggml_new_tensor_2d(ctx, GGML_TYPE_F16, ne[1], ne[2])
  ggml_set_input(x)
  out <- switch(op, scale = ggml_scale(ctx, x, 0.5), sum_rows = ggml_sum_rows(ctx, x))
  backend <- ggml_vulkan_init(0L)
  on.exit(ggml_backend_free(backend), add = TRUE)
  expect_true(ggml_backend_dev_supports_op(ggml_backend_get_device(backend), out),
              label = op)
  buf <- ggml_backend_alloc_ctx_tensors(ctx, backend)
  ggml_backend_tensor_set_data(x, x_data)
  ggml_backend_graph_compute(backend, ggml_build_forward_expand(ctx, out))
  ggml_backend_tensor_get_data(out)
}

test_that("scale and sum_rows on F16 run on the GPU and compute in f32", {
  skip_no_gpu_f16()
  set.seed(52L)
  for (ne in list(c(7, 3), c(600, 5), c(1025, 2))) {
    x <- f16_exact(prod(ne))
    expect_equal(run_unary_f16("scale", x, ne), x * 0.5, tolerance = 0)
    # row sums of f16-exact values: exact in f32 accumulation, and |sum| below
    # 2048 * 2 stays exact once stored back as f16 for these sizes
    s <- colSums(matrix(x, ne[1], ne[2]))
    expect_equal(run_unary_f16("sum_rows", x, ne), s, tolerance = 1e-3)
  }
})
