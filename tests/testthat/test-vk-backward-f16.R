# F16 forward snapshots in the backward kernels, stage 2 (Vulkan):
# SILU_BACK, RMS_NORM_BACK and NORM_BACK with an F16 x (src1) and F32 g / dst
# -- the *_f32_f16 pipelines. Compared with the CPU on F32 x of the same
# values; x is exact in f16 (k / 64), so any difference beyond f32 rounding is
# a kernel defect, not f16 rounding.

skip_no_gpu_bf16 <- function() {
  skip_if(!ggml_vulkan_available(), "Vulkan not available")
  skip_if(ggml_vulkan_device_count() == 0L, "No Vulkan devices")
}

x_f16_exact <- function(n) sample(-128:128, n, replace = TRUE) / 64

run_back <- function(use_gpu, op, g_data, x_data, ne, x_type) {
  ctx <- ggml_init(32 * 1024 * 1024)
  on.exit(ggml_free(ctx), add = TRUE)
  ggml_set_no_alloc(ctx, TRUE)
  g <- ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne[1], ne[2])
  x <- ggml_new_tensor_2d(ctx, x_type, ne[1], ne[2])
  ggml_set_input(g); ggml_set_input(x)
  out <- switch(op,
    silu_back     = ggml_silu_back(ctx, g, x),
    rms_norm_back = ggml_rms_norm_back(ctx, g, x, 1e-5),
    norm_back     = ggml_norm_back(ctx, g, x, 1e-5))
  backend <- if (use_gpu) ggml_vulkan_init(0L) else ggml_backend_cpu_init()
  on.exit(ggml_backend_free(backend), add = TRUE)
  if (!use_gpu) ggml_backend_cpu_set_n_threads(backend, 2L)
  if (use_gpu)
    expect_true(ggml_backend_dev_supports_op(ggml_backend_get_device(backend), out),
                label = paste(op, "supports_op"))
  buf <- ggml_backend_alloc_ctx_tensors(ctx, backend)
  ggml_backend_tensor_set_data(g, g_data)
  ggml_backend_tensor_set_data(x, x_data)
  ggml_backend_graph_compute(backend, ggml_build_forward_expand(ctx, out))
  ggml_backend_tensor_get_data(out)
}

test_that("silu_back, rms_norm_back and norm_back take an F16 x on the GPU", {
  skip_no_gpu_bf16()
  set.seed(61L)
  # rows shorter and longer than the norm shaders' block, several rows; for
  # silu_back the element count crosses 512 and 512 * 512
  shapes <- list(c(7, 3), c(600, 4), c(1025, 2), c(300000, 1))
  for (op in c("silu_back", "rms_norm_back", "norm_back")) for (ne in shapes) {
    if (op != "silu_back" && ne[1] > 5000) next
    g <- rnorm(prod(ne))
    x <- x_f16_exact(prod(ne))
    ref <- run_back(FALSE, op, g, x, ne, GGML_TYPE_F32)
    got <- run_back(TRUE,  op, g, x, ne, GGML_TYPE_F16)
    info <- sprintf("%s %s", op, paste(ne, collapse = "x"))
    expect_lt(max(abs(got - ref)), 1e-4 * max(1, max(abs(ref))), label = info)
    expect_gt(max(abs(ref)), 1e-6)
  }
})

test_that("gelu_back with an F16 x is refused, not run without a pipeline", {
  skip_no_gpu_bf16()
  ctx <- ggml_init(1024 * 1024)
  on.exit(ggml_free(ctx), add = TRUE)
  ggml_set_no_alloc(ctx, TRUE)
  g <- ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 2)
  x <- ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 8, 2)
  out <- ggml_gelu_back(ctx, g, x)
  backend <- ggml_vulkan_init(0L)
  on.exit(ggml_backend_free(backend), add = TRUE)
  expect_false(ggml_backend_dev_supports_op(ggml_backend_get_device(backend), out))
})

# Stage 3: IM2COL of an F16 image into F32 columns (conv2d dW in the f16 graph
# backward) and POOL_2D_BACK with an F16 forward input af. The f16-exact
# values give the same window maxima (ties included) on both sides, so max
# pooling compares exactly as well.

run_im2col <- function(use_gpu, img, ne_img, k, s, p, img_type) {
  ctx <- ggml_init(32 * 1024 * 1024)
  on.exit(ggml_free(ctx), add = TRUE)
  ggml_set_no_alloc(ctx, TRUE)
  kern <- ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k[2], k[1], ne_img[3], 1L)  # shape only
  x <- ggml_new_tensor_4d(ctx, img_type, ne_img[1], ne_img[2], ne_img[3], ne_img[4])
  ggml_set_input(x)
  out <- ggml_im2col(ctx, kern, x, s[2], s[1], p[2], p[1], 1L, 1L, TRUE, GGML_TYPE_F32)
  backend <- if (use_gpu) ggml_vulkan_init(0L) else ggml_backend_cpu_init()
  on.exit(ggml_backend_free(backend), add = TRUE)
  if (!use_gpu) ggml_backend_cpu_set_n_threads(backend, 2L)
  if (use_gpu)
    expect_true(ggml_backend_dev_supports_op(ggml_backend_get_device(backend), out),
                label = "im2col f16 supports_op")
  buf <- ggml_backend_alloc_ctx_tensors(ctx, backend)
  ggml_backend_tensor_set_data(x, img)
  ggml_backend_graph_compute(backend, ggml_build_forward_expand(ctx, out))
  ggml_backend_tensor_get_data(out)
}

test_that("im2col takes an F16 image into F32 columns on the GPU", {
  skip_no_gpu_bf16()
  set.seed(62L)
  # ne_img = c(W, H, C, N); k, s, p as c(H, W)
  cases <- list(list(ne = c(6, 7, 2, 3), k = c(3, 2), s = c(1, 2), p = c(1, 0)),
                list(ne = c(17, 9, 3, 2), k = c(2, 3), s = c(2, 1), p = c(0, 1)))
  for (cs in cases) {
    img <- x_f16_exact(prod(cs$ne))
    ref <- run_im2col(FALSE, img, cs$ne, cs$k, cs$s, cs$p, GGML_TYPE_F32)
    got <- run_im2col(TRUE,  img, cs$ne, cs$k, cs$s, cs$p, GGML_TYPE_F16)
    expect_equal(got, ref, tolerance = 0, info = paste(cs$ne, collapse = "x"))
  }
})

run_pool_back <- function(use_gpu, g, af, ne_af, k, s, p, op, af_type) {
  ctx <- ggml_init(32 * 1024 * 1024)
  on.exit(ggml_free(ctx), add = TRUE)
  ggml_set_no_alloc(ctx, TRUE)
  OW <- (ne_af[1] + 2 * p[2] - k[2]) %/% s[2] + 1
  OH <- (ne_af[2] + 2 * p[1] - k[1]) %/% s[1] + 1
  gt <- ggml_new_tensor_4d(ctx, GGML_TYPE_F32, OW, OH, ne_af[3], ne_af[4])
  ft <- ggml_new_tensor_4d(ctx, af_type, ne_af[1], ne_af[2], ne_af[3], ne_af[4])
  ggml_set_input(gt); ggml_set_input(ft)
  out <- ggml_pool_2d_back(ctx, gt, ft, op, k0 = k[2], k1 = k[1], s0 = s[2], s1 = s[1],
                           p0 = p[2], p1 = p[1])
  backend <- if (use_gpu) ggml_vulkan_init(0L) else ggml_backend_cpu_init()
  on.exit(ggml_backend_free(backend), add = TRUE)
  if (!use_gpu) ggml_backend_cpu_set_n_threads(backend, 2L)
  if (use_gpu)
    expect_true(ggml_backend_dev_supports_op(ggml_backend_get_device(backend), out),
                label = "pool_2d_back f16 supports_op")
  buf <- ggml_backend_alloc_ctx_tensors(ctx, backend)
  ggml_backend_tensor_set_data(gt, g[seq_len(OW * OH * ne_af[3] * ne_af[4])])
  ggml_backend_tensor_set_data(ft, af)
  ggml_backend_graph_compute(backend, ggml_build_forward_expand(ctx, out))
  ggml_backend_tensor_get_data(out)
}

test_that("pool_2d_back takes an F16 af on the GPU (max and avg)", {
  skip_no_gpu_bf16()
  set.seed(63L)
  ne <- c(7, 6, 3, 2)                          # W, H, C, N
  af <- x_f16_exact(prod(ne))
  g  <- rnorm(prod(ne))
  for (op in c(GGML_OP_POOL_MAX, GGML_OP_POOL_AVG)) {
    for (cs in list(list(k = c(2, 3), s = c(2, 2), p = c(0, 1)),
                    list(k = c(3, 2), s = c(1, 2), p = c(1, 0)))) {
      ref <- run_pool_back(FALSE, g, af, ne, cs$k, cs$s, cs$p, op, GGML_TYPE_F32)
      got <- run_pool_back(TRUE,  g, af, ne, cs$k, cs$s, cs$p, op, GGML_TYPE_F16)
      expect_equal(got, ref, tolerance = 1e-6,
                   info = paste(if (op == GGML_OP_POOL_MAX) "max" else "avg",
                                paste(unlist(cs), collapse = ",")))
    }
  }
})

# Stage 4: FLASH_ATTN_BACK with F16 q/k/v (the forward snapshots), F32 d and
# packed output -- flash_attn_back_f32_f16. q/k/v exact in f16, so the F16
# kernel must give the F32 kernel's gradients up to float summation order
# (dk/dv accumulate with atomics, so not bit for bit).

run_fab <- function(backend_kind, q, k, v, d, scale, mask, qkv_type) {
  ctx <- ggml_init(64 * 1024 * 1024)
  on.exit(ggml_free(ctx), add = TRUE)
  ggml_set_no_alloc(ctx, TRUE)
  mk <- function(a, ty) ggml_new_tensor_4d(ctx, ty, dim(a)[1], dim(a)[2], dim(a)[3], dim(a)[4])
  tq <- mk(q, qkv_type); tk <- mk(k, qkv_type); tv <- mk(v, qkv_type)
  td <- mk(d, GGML_TYPE_F32)
  tm <- if (!is.null(mask)) ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nrow(mask), ncol(mask))
  out <- ggml_flash_attn_back(ctx, tq, tk, tv, tm, td, scale)
  be <- if (backend_kind == "gpu") ggml_vulkan_init(0L) else ggml_backend_cpu_init()
  on.exit(ggml_backend_free(be), add = TRUE)
  if (backend_kind == "cpu") ggml_backend_cpu_set_n_threads(be, 2L)
  if (backend_kind == "gpu")
    expect_true(ggml_backend_dev_supports_op(ggml_backend_get_device(be), out),
                label = "flash_attn_back supports_op")
  buf <- ggml_backend_alloc_ctx_tensors(ctx, be)
  ggml_backend_tensor_set_data(tq, as.numeric(q))
  ggml_backend_tensor_set_data(tk, as.numeric(k))
  ggml_backend_tensor_set_data(tv, as.numeric(v))
  ggml_backend_tensor_set_data(td, as.numeric(d))
  if (!is.null(tm)) ggml_backend_tensor_set_data(tm, as.numeric(mask))
  ggml_backend_graph_compute(be, ggml_build_forward_expand(ctx, out))
  ggml_backend_tensor_get_data(out)
}

test_that("flash_attn_back takes F16 q/k/v on the GPU", {
  skip_no_gpu_bf16()
  set.seed(64L)
  for (cs in list(list(DK = 8L, N = 5L, M = 7L, H = 1L, B = 1L, causal = FALSE),
                  list(DK = 16L, N = 6L, M = 6L, H = 2L, B = 2L, causal = TRUE),
                  list(DK = 64L, N = 33L, M = 40L, H = 2L, B = 1L, causal = FALSE))) {
    DK <- cs$DK; N <- cs$N; M <- cs$M; H <- cs$H; B <- cs$B
    q <- array(x_f16_exact(DK * N * H * B) / 2, c(DK, N, H, B))
    k <- array(x_f16_exact(DK * M * H * B) / 2, c(DK, M, H, B))
    v <- array(x_f16_exact(DK * M * H * B), c(DK, M, H, B))
    d <- array(rnorm(DK * H * N * B), c(DK, H, N, B))
    mask <- NULL
    if (cs$causal) {
      mask <- matrix(0, M, N)
      for (n in seq_len(N)) if (n < M) mask[(n + 1L):M, n] <- -Inf
    }
    scale <- 1 / sqrt(DK)
    info <- sprintf("DK=%d N=%d M=%d H=%d B=%d causal=%s", DK, N, M, H, B, cs$causal)
    g32 <- run_fab("gpu", q, k, v, d, scale, mask, GGML_TYPE_F32)
    g16 <- run_fab("gpu", q, k, v, d, scale, mask, GGML_TYPE_F16)
    cpu <- run_fab("cpu", q, k, v, d, scale, mask, GGML_TYPE_F32)
    expect_lt(max(abs(g16 - g32)), 1e-4 * max(1, max(abs(g32))), label = info)
    expect_lt(max(abs(g16 - cpu)), 1e-3 * max(1, max(abs(cpu))), label = info)
    expect_gt(max(abs(g32)), 1e-6)
  }
})
