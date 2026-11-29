# A dependency chain far longer than the recursive (upstream) traversal could
# take: with an 8 MB C stack it crashed the process between 1e5 and 3e5 nodes
# (inst/scripts/probe_graph_visit_depth.R). The iterative ggml_visit_parents_graph
# must build it; the chain is also allocated and computed on the CPU, so a
# recursion anywhere else on that path would show here too. Heavy (listed in
# tests/testthat.R).

test_that("a 3e5-node chain builds, allocates and computes", {
  n <- 300000L
  ctx <- ggml_init(n * ggml_tensor_overhead() + 64 * 1024 * 1024, no_alloc = TRUE)
  on.exit(ggml_free(ctx), add = TRUE)
  x <- ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4L)
  ggml_set_input(x)
  y <- x
  for (i in seq_len(n)) y <- ggml_scale(ctx, y, 1)
  g <- .ag_graph_build(list(y), "deep chain test")
  on.exit(ggml_free(g$ctx), add = TRUE)
  expect_equal(ggml_graph_n_nodes(g$graph), n)

  backend <- ggml_backend_cpu_init()
  on.exit(ggml_backend_free(backend), add = TRUE)
  galloc <- ggml_gallocr_new()
  on.exit(ggml_gallocr_free(galloc), add = TRUE)
  expect_true(isTRUE(ggml_gallocr_alloc_graph(galloc, g$graph)))
  ggml_backend_tensor_set_data(x, c(1, -2, 3.5, 0))
  ggml_backend_graph_compute(backend, g$graph)
  expect_equal(ggml_backend_tensor_get_data(y), c(1, -2, 3.5, 0))
})
