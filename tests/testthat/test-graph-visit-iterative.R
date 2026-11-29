# The graph traversal (ggml_visit_parents_graph, src/ggml-graph.c) is iterative
# in ggmlR; upstream's is recursive. The self-check builds the same roots both
# ways and compares nodes[], leafs[], use_counts and the tensor flags -- the
# order of nodes[] is what the scheduler, ggml-alloc and the Vulkan
# graph_optimize depend on, so it has to be identical, not just equivalent.
# Heavy (listed in tests/testthat.R): kept as the guard for the ggmlR divergence
# in ggml_visit_parents_graph -- rerun it after any upstream sync of ggml-graph.c.

# Tensors live in a context of their own (no_alloc); each check builds its
# three graphs in a fresh context sized for them, freed afterwards.
gv_ctx <- function(n_tensors) {
  ggml_init(n_tensors * ggml_tensor_overhead() + 1024 * 1024, no_alloc = TRUE)
}

gv_check <- function(roots, compute = rep(TRUE, length(roots)), order = 0L, size = 8192) {
  gbytes <- .Call("R_ggml_graph_overhead_custom", as.double(size), FALSE, PACKAGE = "ggmlR")
  gctx <- ggml_init(3 * gbytes + 1024 * 1024, no_alloc = TRUE)
  on.exit(ggml_free(gctx))
  .Call("R_ggml_graph_visit_selfcheck", gctx, roots, as.logical(compute),
        as.integer(order), as.double(size), PACKAGE = "ggmlR")
}

test_that("diamond and repeated source: same graph both ways, both orders", {
  ctx <- gv_ctx(64); on.exit(ggml_free(ctx))
  a <- ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4L)
  b <- ggml_scale(ctx, a, 2)
  c <- ggml_neg(ctx, a)
  d <- ggml_add(ctx, b, c)
  e <- ggml_add(ctx, d, d)          # the same source twice: use_count 2
  for (ord in 0:1) {
    expect_match(gv_check(list(d), order = ord), "^ok nodes=3 leafs=1$")
    expect_match(gv_check(list(e), order = ord), "^ok nodes=4 leafs=1$")
  }
})

test_that("several roots, every compute combination (spreading the COMPUTE flag)", {
  ctx <- gv_ctx(64); on.exit(ggml_free(ctx))
  a <- ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4L)
  w <- ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4L)
  ggml_set_param(w)                 # a parameter goes to nodes[], not leafs[]
  b <- ggml_mul(ctx, a, w)
  c <- ggml_sigmoid(ctx, b)
  d <- ggml_add(ctx, c, a)
  e <- ggml_tanh(ctx, d)
  f <- ggml_add(ctx, e, b)
  roots <- list(c, d, f)
  combos <- as.matrix(expand.grid(rep(list(c(FALSE, TRUE)), 3)))
  for (ord in 0:1) for (k in seq_len(nrow(combos))) {
    res <- gv_check(roots, compute = combos[k, ], order = ord)
    expect_match(res, "^ok ", info = paste(ord, paste(combos[k, ], collapse = ",")))
  }
})

test_that("random DAGs (views, unary and binary ops, params, random roots)", {
  for (seed in 1:3) {
    set.seed(seed)
    n_ops <- 3000L
    ctx <- gv_ctx(n_ops + 64)
    pool <- lapply(1:6, function(i) ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4L))
    ggml_set_param(pool[[2]]); ggml_set_param(pool[[5]])
    for (i in seq_len(n_ops)) {
      x <- pool[[sample.int(length(pool), 1L)]]
      y <- pool[[sample.int(length(pool), 1L)]]
      pool[[length(pool) + 1L]] <- switch(sample.int(7L, 1L),
        ggml_add(ctx, x, y), ggml_mul(ctx, x, y), ggml_scale(ctx, x, 0.5),
        ggml_neg(ctx, x), ggml_sigmoid(ctx, x), ggml_tanh(ctx, x),
        ggml_view_1d(ctx, x, 4L, 0))
    }
    tail_idx <- seq.int(length(pool) - 500L, length(pool))
    roots <- pool[sample(tail_idx, 6L)]
    compute <- sample(c(TRUE, FALSE), 6L, replace = TRUE)
    for (ord in 0:1)
      expect_match(gv_check(roots, compute, ord, 16384), "^ok ",
                   info = paste("seed", seed, "order", ord))
    ggml_free(ctx)
  }
})

test_that("a 5e4-node chain: same graph both ways (past the 256 on-stack frames)", {
  n <- 50000L
  size <- n + 64
  ctx <- gv_ctx(n + 16); on.exit(ggml_free(ctx))
  y <- ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4L)
  for (i in seq_len(n)) y <- ggml_scale(ctx, y, 1)
  expect_match(gv_check(list(y), size = size), sprintf("^ok nodes=%d leafs=1$", n))
})
