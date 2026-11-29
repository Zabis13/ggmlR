# .ag_bwd_wanted_leaves: the leaves of a tape that need a gradient. It replaced
# a loop that grew one vector with c() over every input (O(n^2)); the result
# must match that loop exactly, order included.

wl_old <- function(nodes) {
  produced <- vapply(nodes, function(nd) as.character(nd$output_id), character(1))
  wanted <- character(0)
  for (nd in nodes)
    for (i in nd$inputs)
      if (is_ag_tensor(i) && isTRUE(i$requires_grad))
        wanted <- c(wanted, as.character(i$id))
  setdiff(unique(wanted), produced)
}

test_that("empty tape gives character(0)", {
  expect_identical(.ag_bwd_wanted_leaves(list()), character(0))
  expect_identical(.ag_bwd_wanted_leaves(list()), wl_old(list()))
})

test_that("tape without requires_grad inputs gives character(0)", {
  x <- ag_tensor(matrix(1:4 + 0, 2, 2))
  nodes <- list(
    list(output_id = 1000001L, inputs = list(x, 3)),
    list(output_id = 1000002L, inputs = list()),
    list(output_id = 1000003L, inputs = NULL)
  )
  expect_identical(.ag_bwd_wanted_leaves(nodes), character(0))
  expect_identical(.ag_bwd_wanted_leaves(nodes), wl_old(nodes))
})

test_that("real tape (LSTM, shared weights, repeated inputs) matches the old loop", {
  old_dev <- .ag_device_state$device
  on.exit(ag_device(old_dev), add = TRUE)
  ag_device("cpu")
  set.seed(3)
  layer <- ag_lstm(2L, 3L, init = "torch")
  head  <- ag_linear(3L, 1L)
  xs <- lapply(1:5, function(t) ag_tensor(matrix(rnorm(4), 2, 2)))
  with_grad_tape({
    r <- layer$forward(xs)
    loss <- ag_mse_loss(head$forward(r$outputs[[5]]), ag_tensor(matrix(0, 1, 2)))
  })
  nodes <- .ag_tape$nodes$get()
  expect_gt(length(nodes), 20L)
  got <- .ag_bwd_wanted_leaves(nodes)
  expect_identical(got, wl_old(nodes))
  # the leaves are exactly the parameters (inputs xs have no requires_grad)
  ps <- c(layer$parameters(), list(head$W, head$b))
  expect_setequal(got, vapply(ps, function(p) as.character(p$id), character(1)))
})
