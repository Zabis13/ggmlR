# CROSS_ENTROPY_LOSS_EXT / _BACK (ggmlR extension): sparse I32 or dense F32
# labels, label smoothing eps, focal gamma, per-class alpha.
#
# Checked against a closed form written in R (double, through log-softmax),
# not only against another backend: two equally wrong kernels would agree.

# ---- R reference -------------------------------------------------------------

ce_ext_ref <- function(Z, labels, eps = 0, gamma = 0, alpha = NULL) {
  # Z: C x N logits; labels: integer N (0-based, sparse) or C x N matrix (dense)
  C <- nrow(Z); N <- ncol(Z)
  loss <- 0
  G <- matrix(0, C, N)
  for (i in seq_len(N)) {
    if (is.matrix(labels)) {
      q <- labels[, i] * (1 - eps) + eps / C
    } else {
      y <- labels[i]
      if (y < 0 || y >= C) next            # out-of-range: row skipped
      q <- rep(eps / C, C); q[y + 1] <- q[y + 1] + 1 - eps
    }
    z  <- Z[, i]
    m  <- max(z)
    lp <- z - (m + log(sum(exp(z - m))))
    p  <- exp(lp)
    u  <- -expm1(lp)
    f  <- if (is.null(alpha)) q else alpha * q
    ug <- if (gamma == 0) rep(1, C) else u^gamma
    loss <- loss - sum(f * ug * lp)
    r  <- ifelse(u > 0, lp / u, -1)
    pg <- if (gamma == 0) rep(-1, C) else gamma * p * ug * r - ug
    S  <- sum(f * pg)
    G[, i] <- f * pg - p * S
  }
  list(loss = loss / N, grad = G / N)
}

# ---- graph helpers (CPU, allocated context) ----------------------------------

# Builds loss = ce_ext(logits, labels, alpha), runs forward + backward on the
# CPU and returns loss and d loss / d logits.
run_ce_ext_cpu <- function(Z, labels, eps = 0, gamma = 0, alpha = NULL) {
  ctx <- ggml_init(32 * 1024 * 1024)
  on.exit(ggml_free(ctx))
  C <- nrow(Z); N <- ncol(Z)
  z <- ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, N)
  ggml_set_f32(z, as.numeric(Z))
  if (is.matrix(labels)) {
    y <- ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, N)
    ggml_set_f32(y, as.numeric(labels))
  } else {
    y <- ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N)
    ggml_set_i32(y, as.integer(labels))
  }
  a <- NULL
  if (!is.null(alpha)) {
    a <- ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C)
    ggml_set_f32(a, as.numeric(alpha))
  }
  ggml_set_param(z)
  loss <- ggml_cross_entropy_loss_ext(ctx, z, y, a, eps = eps, gamma = gamma)
  ggml_set_loss(loss)
  graph <- ggml_build_forward_expand_grads(ctx, loss)
  ggml_build_backward_expand(ctx, graph)
  ggml_graph_reset(graph)          # without this the gradients are silently 0
  ggml_graph_compute(ctx, graph)
  list(loss = ggml_get_f32(loss),
       grad = matrix(ggml_get_f32(ggml_graph_get_grad(graph, z)), C, N))
}

# Old op, same harness, for the eps = gamma = 0 equivalence.
run_ce_old_cpu <- function(Z, Y) {
  ctx <- ggml_init(32 * 1024 * 1024)
  on.exit(ggml_free(ctx))
  C <- nrow(Z); N <- ncol(Z)
  z <- ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, N)
  y <- ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, N)
  ggml_set_f32(z, as.numeric(Z)); ggml_set_f32(y, as.numeric(Y))
  ggml_set_param(z)
  loss <- ggml_cross_entropy_loss(ctx, z, y)
  ggml_set_loss(loss)
  graph <- ggml_build_forward_expand_grads(ctx, loss)
  ggml_build_backward_expand(ctx, graph)
  ggml_graph_reset(graph)
  ggml_graph_compute(ctx, graph)
  list(loss = ggml_get_f32(loss),
       grad = matrix(ggml_get_f32(ggml_graph_get_grad(graph, z)), C, N))
}

one_hot <- function(labels, C) {
  Y <- matrix(0, C, length(labels))
  Y[cbind(labels + 1L, seq_along(labels))] <- 1
  Y
}

# ---- correctness ---------------------------------------------------------------

test_that("cross_entropy_loss_ext matches the R closed form (sparse and dense)", {
  set.seed(101)
  C <- 7L; N <- 5L
  for (eps in c(0, 0.1, 0.3)) for (gamma in c(0, 0.5, 2)) for (use_a in c(FALSE, TRUE)) {
    Z <- matrix(rnorm(C * N, sd = 2), C, N)
    lab <- sample(0:(C - 1L), N, TRUE)
    alpha <- if (use_a) runif(C, 0.2, 2) else NULL
    info <- sprintf("eps=%g gamma=%g alpha=%s", eps, gamma, use_a)

    ref <- ce_ext_ref(Z, lab, eps, gamma, alpha)
    got <- run_ce_ext_cpu(Z, lab, eps, gamma, alpha)
    expect_equal(got$loss, ref$loss, tolerance = 1e-5, info = paste("sparse", info))
    expect_equal(got$grad, ref$grad, tolerance = 1e-5, info = paste("sparse", info))

    # soft dense labels, not summing to 1 (the op must not normalise them)
    Ys <- matrix(runif(C * N), C, N)
    ref <- ce_ext_ref(Z, Ys, eps, gamma, alpha)
    got <- run_ce_ext_cpu(Z, Ys, eps, gamma, alpha)
    expect_equal(got$loss, ref$loss, tolerance = 1e-5, info = paste("dense", info))
    expect_equal(got$grad, ref$grad, tolerance = 1e-5, info = paste("dense", info))
  }
})

test_that("sparse indices and dense one-hot give the same loss and gradient", {
  # Catches a divergence between the two label-reading branches of the kernel.
  set.seed(102)
  C <- 6L; N <- 8L
  for (eps in c(0, 0.2)) for (gamma in c(0, 0.7, 3)) for (use_a in c(FALSE, TRUE)) {
    Z <- matrix(rnorm(C * N, sd = 3), C, N)
    lab <- sample(0:(C - 1L), N, TRUE)
    alpha <- if (use_a) runif(C, 0.5, 1.5) else NULL
    s <- run_ce_ext_cpu(Z, lab, eps, gamma, alpha)
    d <- run_ce_ext_cpu(Z, one_hot(lab, C), eps, gamma, alpha)
    info <- sprintf("eps=%g gamma=%g alpha=%s", eps, gamma, use_a)
    expect_equal(s$loss, d$loss, tolerance = 1e-6, info = info)
    expect_equal(s$grad, d$grad, tolerance = 1e-6, info = info)
  }
})

test_that("eps = 0, gamma = 0, no alpha is the old ggml_cross_entropy_loss", {
  set.seed(103)
  C <- 5L; N <- 6L
  Z <- matrix(rnorm(C * N), C, N)
  lab <- sample(0:(C - 1L), N, TRUE)
  Y1 <- one_hot(lab, C)
  Ysoft <- apply(matrix(runif(C * N), C, N), 2, function(v) v / sum(v))
  old <- run_ce_old_cpu(Z, Y1)
  expect_equal(run_ce_ext_cpu(Z, lab)$loss, old$loss, tolerance = 1e-6)
  expect_equal(run_ce_ext_cpu(Z, lab)$grad, old$grad, tolerance = 1e-6)
  expect_equal(run_ce_ext_cpu(Z, Y1)$loss,  old$loss, tolerance = 1e-6)
  old_s <- run_ce_old_cpu(Z, Ysoft)
  expect_equal(run_ce_ext_cpu(Z, Ysoft)$loss, old_s$loss, tolerance = 1e-6)
  expect_equal(run_ce_ext_cpu(Z, Ysoft)$grad, old_s$grad, tolerance = 1e-6)
})

test_that("cross_entropy_loss_ext stays finite for logits of +-1000", {
  C <- 5L
  Z <- matrix(c(1000, -1000, 0, 5, -5,
                -1000, 1000, 1000, 0, 0,
                0, 0, 0, 0, 0,
                1e-3, 800, -800, 0, 0), C, 4L)
  lab <- c(0L, 0L, 2L, 1L)      # 2nd column: true class has p ~ 0
  for (gamma in c(0, 0.5, 2)) for (eps in c(0, 0.1)) {
    ref <- ce_ext_ref(Z, lab, eps, gamma)
    for (labels in list(lab, one_hot(lab, C))) {
      got <- run_ce_ext_cpu(Z, labels, eps, gamma)
      info <- sprintf("gamma=%g eps=%g %s", gamma, eps,
                      if (is.matrix(labels)) "dense" else "sparse")
      expect_true(is.finite(got$loss), info = info)
      expect_true(all(is.finite(got$grad)), info = info)
      expect_equal(got$loss, ref$loss, tolerance = 1e-5, info = info)
      expect_equal(got$grad, ref$grad, tolerance = 1e-5, info = info)
    }
  }
  # p == 1 exactly with 0 < gamma < 1: (1-p)^(gamma-1) must not appear alone.
  got <- run_ce_ext_cpu(matrix(c(1000, 0, 0, 0, 0), C, 1L), 0L, 0, 0.5)
  expect_equal(got$loss, 0)
  expect_true(all(is.finite(got$grad)))
})

test_that("a sparse label outside [0, C) contributes nothing and reads nothing", {
  set.seed(104)
  C <- 4L; N <- 4L
  Z <- matrix(rnorm(C * N), C, N)
  lab <- c(1L, -1L, C, 2L)     # rows 2 and 3 out of range on both sides
  for (gamma in c(0, 2)) {
    got <- run_ce_ext_cpu(Z, lab, eps = 0.1, gamma = gamma)
    ref <- ce_ext_ref(Z, lab, eps = 0.1, gamma = gamma)
    expect_equal(got$loss, ref$loss, tolerance = 1e-6)
    expect_equal(got$grad[, 2:3], matrix(0, C, 2))
    # the skipped rows still count in N
    keep <- run_ce_ext_cpu(Z[, c(1, 4)], lab[c(1, 4)], eps = 0.1, gamma = gamma)
    expect_equal(got$loss, keep$loss * 2 / N, tolerance = 1e-6)
  }
})

# ---- graph-build errors ----------------------------------------------------------

test_that("cross_entropy_loss_ext rejects bad labels, alpha and parameters at build time", {
  ctx <- ggml_init(8 * 1024 * 1024)
  on.exit(ggml_free(ctx))
  z   <- ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4L, 3L)
  ok  <- ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3L)
  expect_error(ggml_cross_entropy_loss_ext(ctx, z, ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2L)))
  expect_error(ggml_cross_entropy_loss_ext(ctx, z, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4L, 2L)))
  expect_error(ggml_cross_entropy_loss_ext(ctx, z, ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4L, 3L)))
  expect_error(ggml_cross_entropy_loss_ext(ctx, z, ok, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3L)))
  expect_error(ggml_cross_entropy_loss_ext(ctx, z, ok, eps = 1.5))
  expect_error(ggml_cross_entropy_loss_ext(ctx, z, ok, gamma = -1))
  expect_error(ggml_cross_entropy_loss_ext(ctx, z, ok, gamma = Inf))
  # valid combination builds
  expect_false(is.null(ggml_cross_entropy_loss_ext(ctx, z, ok,
    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4L), eps = 0.1, gamma = 2)))
})

test_that("asking for a gradient of the labels or alpha is an error, not a silent zero", {
  for (what in c("labels", "alpha")) {
    ctx <- ggml_init(8 * 1024 * 1024)
    z <- ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3L, 2L)
    y <- ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3L, 2L)
    a <- ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3L)
    ggml_set_f32(z, runif(6)); ggml_set_f32(y, runif(6)); ggml_set_f32(a, rep(1, 3))
    ggml_set_param(z)
    ggml_set_param(if (what == "labels") y else a)
    loss <- ggml_cross_entropy_loss_ext(ctx, z, y, a, gamma = 1)
    ggml_set_loss(loss)
    graph <- ggml_build_forward_expand_grads(ctx, loss)
    expect_error(ggml_build_backward_expand(ctx, graph), info = what)
    ggml_free(ctx)
  }
})

# ---- through the scheduler with Vulkan (CPU fallback until the shaders land) ----

test_that("cross_entropy_loss_ext runs through a Vulkan scheduler and matches the CPU", {
  skip_if_not(ggml_vulkan_available(), "no Vulkan device")
  set.seed(105)
  C <- 10L; N <- 33L
  Z <- matrix(rnorm(C * N, sd = 2), C, N)
  lab <- sample(0:(C - 1L), N, TRUE)
  alpha <- runif(C, 0.5, 2)

  run_sched <- function(labels) {
    vk <- ggml_vulkan_init(0)
    on.exit(ggml_vulkan_free(vk), add = TRUE, after = FALSE)
    cs <- ggml_init(16e6, no_alloc = TRUE)
    on.exit(ggml_free(cs), add = TRUE, after = FALSE)
    z <- ggml_new_tensor_2d(cs, GGML_TYPE_F32, C, N)
    y <- if (is.matrix(labels)) ggml_new_tensor_2d(cs, GGML_TYPE_F32, C, N)
         else ggml_new_tensor_1d(cs, GGML_TYPE_I32, N)
    a <- ggml_new_tensor_1d(cs, GGML_TYPE_F32, C)
    d <- ggml_new_tensor_1d(cs, GGML_TYPE_F32, 1L)
    buf <- ggml_backend_alloc_ctx_tensors(cs, vk)
    on.exit(ggml_backend_buffer_free(buf), add = TRUE, after = FALSE)
    ggml_backend_tensor_set_data(z, as.numeric(Z))
    ggml_backend_tensor_set_data(y, if (is.matrix(labels)) as.numeric(labels) else as.integer(labels))
    ggml_backend_tensor_set_data(a, alpha)
    ggml_backend_tensor_set_data(d, 1)

    # One graph per output: the R ggml_build_forward_expand() returns a new
    # graph on every call, so a second call does not extend the first.
    run_one <- function(build) {
      g <- ggml_init(16e6, no_alloc = TRUE)
      on.exit(ggml_free(g), add = TRUE, after = FALSE)
      out <- build(g)
      ggml_set_output(out)
      gr <- ggml_build_forward_expand(g, out)
      s <- ggml_backend_sched_new(list(vk), parallel = FALSE)
      on.exit(ggml_backend_sched_free(s), add = TRUE, after = FALSE)
      ggml_backend_sched_alloc_graph(s, gr)
      ggml_backend_sched_graph_compute(s, gr)
      ggml_backend_tensor_get_data(out)
    }
    list(loss = run_one(function(g)
           ggml_cross_entropy_loss_ext(g, z, y, a, eps = 0.1, gamma = 2)),
         grad = matrix(run_one(function(g)
           ggml_cross_entropy_loss_ext_back(g, z, y, a, d, eps = 0.1, gamma = 2)), C, N))
  }

  ref <- ce_ext_ref(Z, lab, 0.1, 2, alpha)
  for (labels in list(lab, one_hot(lab, C))) {
    got <- run_sched(labels)
    expect_equal(got$loss, ref$loss, tolerance = 1e-5)
    expect_equal(got$grad, ref$grad, tolerance = 1e-5)
  }
})
