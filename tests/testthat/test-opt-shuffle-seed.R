# Seeding of the optimizer context's shuffle RNG (DIVERGENCE in ggml-opt.cpp,
# helper r_opt_dataset_shuffle in r_interface_opt.c): seeded from R's RNG once
# per context, lazily at the first shuffle; never reseeded, not even by
# ggml_opt_reset().

rs_state <- function() get(".Random.seed", envir = globalenv())
rs_perm  <- function(dataset) .Call("R_ggml_opt_dataset_permutation", dataset,
                                    PACKAGE = "ggmlR")
rs_seeded <- function(opt_ctx) .Call("R_ggml_opt_rng_seeded", opt_ctx,
                                     PACKAGE = "ggmlR")

rs_dataset <- function(ndata = 100L) {
  ggml_opt_dataset_init(type_data = GGML_TYPE_F32, type_label = GGML_TYPE_F32,
                        ne_datapoint = 4, ne_label = 1, ndata = ndata,
                        ndata_shard = 1)
}

# A bare optimizer context: enough for ggml_opt_dataset_shuffle().
rs_with_ctx <- function(fn) {
  cpu   <- ggml_backend_cpu_init()
  sched <- ggml_backend_sched_new(list(cpu), parallel = FALSE)
  ctx   <- ggml_opt_init(sched = sched, loss_type = ggml_opt_loss_type_mse(),
                         optimizer = ggml_opt_optimizer_type_adamw())
  on.exit({
    ggml_opt_free(ctx)
    ggml_backend_sched_free(sched)
    ggml_backend_free(cpu)
  })
  fn(ctx)
}

# Permutation after one shuffle of a fresh dataset on a fresh context.
rs_first_perm <- function(seed) {
  rs_with_ctx(function(ctx) {
    d <- rs_dataset(); on.exit(ggml_opt_dataset_free(d))
    set.seed(seed)
    ggml_opt_dataset_shuffle(ctx, d, -1)
    rs_perm(d)
  })
}

test_that("seed conversion: floor(u * 2^32), clamped, no overflow near 1", {
  f <- function(u) .Call("R_ggml_opt_seed_from_unif", u, PACKAGE = "ggmlR")
  expect_identical(f(0), 0)
  expect_identical(f(0.5), 2^31)
  expect_identical(f(1 - 2^-53), 2^32 - 1)        # largest double below 1
  expect_identical(f(1 - 2^-32), 2^32 - 1)
  expect_identical(f(1 - 2^-31), 2^32 - 2)
  expect_identical(f(1), 2^32 - 1)                # out of range: clamped
  expect_identical(f(-0.25), 0)
  expect_identical(f(NaN), 0)
})

test_that("set.seed reproduces and varies the dataset shuffle", {
  p1 <- rs_first_perm(1L)
  expect_identical(rs_first_perm(1L), p1)
  expect_false(identical(rs_first_perm(2L), p1))
  expect_setequal(p1, 1:100)   # the permutation getter is 1-based
})

test_that("seeding is lazy: one R draw at the first shuffle, none after", {
  rs_with_ctx(function(ctx) {
    d <- rs_dataset(); on.exit(ggml_opt_dataset_free(d))

    set.seed(11L)
    s0 <- rs_state()
    expect_false(rs_seeded(ctx))                 # ggml_opt_init draws nothing
    expect_identical(rs_state(), s0)

    ggml_opt_dataset_shuffle(ctx, d, -1)
    expect_true(rs_seeded(ctx))
    s1 <- rs_state()
    set.seed(11L); invisible(runif(1L))          # exactly one unif_rand()
    expect_identical(s1, rs_state())

    p_a <- rs_perm(d)
    ggml_opt_dataset_shuffle(ctx, d, -1)         # continues the stream
    expect_identical(rs_state(), s1)
    expect_false(identical(rs_perm(d), p_a))     # epochs get different orders
  })
})

test_that("ggml_opt_reset does not reseed: a reused context continues its stream", {
  ggml_set_n_threads(2L)
  inp <- ggml_input(shape = 4L)
  out <- inp |> ggml_layer_dense(1L)
  m   <- ggml_compile(ggml_model(inputs = inp, outputs = out),
                      optimizer = "adam", loss = "mse", backend = "cpu")
  gi  <- ggmlR:::nn_build_functional_graph(m, 4L, training = TRUE)
  init <- ggml_opt_init_for_fit(
    sched = m$compilation$sched, loss_type = ggml_opt_loss_type_mse(),
    optimizer = ggml_opt_optimizer_type_adamw(), opt_period = 1L,
    ctx_compute = gi$ctx_compute, inputs = gi$inputs[[1L]],
    outputs = gi$outputs[[1L]])
  ctx <- init$opt_ctx
  on.exit({
    ggml_opt_free(ctx)
    ggml_free(gi$ctx_compute)
    ggml_backend_buffer_free(gi$buffer)
    ggml_free(gi$ctx_weights)
    ggml_backend_sched_free(m$compilation$sched)
    ggml_backend_free(m$compilation$backend)
    if (!is.null(m$compilation$cpu_backend)) ggml_backend_free(m$compilation$cpu_backend)
  })

  d1 <- rs_dataset(); d2 <- rs_dataset()
  on.exit({ ggml_opt_dataset_free(d1); ggml_opt_dataset_free(d2) },
          add = TRUE, after = FALSE)

  set.seed(1L)
  ggml_opt_dataset_shuffle(ctx, d1, -1)
  expect_identical(rs_perm(d1), rs_first_perm(1L))   # same as a fresh context

  ggml_opt_reset(ctx, optimizer = TRUE)
  expect_true(rs_seeded(ctx))

  # Same seed, reused context, fresh dataset: no new draw, and the order is
  # NOT the fresh-context order -- documented in ?ggml_opt_reset.
  set.seed(1L)
  s0 <- rs_state()
  ggml_opt_dataset_shuffle(ctx, d2, -1)
  expect_identical(rs_state(), s0)
  expect_false(identical(rs_perm(d2), rs_first_perm(1L)))
})

test_that("ggml_fit on the dataset path follows set.seed", {
  ggml_set_n_threads(2L)
  set.seed(42L)
  x <- matrix(runif(64L * 4L), 64L); y <- matrix(rowSums(x), ncol = 1L)
  run <- function(seed) {
    inp <- ggml_input(shape = 4L)
    out <- inp |> ggml_layer_dense(8L, activation = "relu") |> ggml_layer_dense(1L)
    set.seed(1L)
    m <- ggml_compile(ggml_model(inputs = inp, outputs = out),
                      optimizer = "adam", loss = "mse", backend = "cpu")
    set.seed(seed)
    m <- ggml_fit(m, x, y, epochs = 2L, batch_size = 16L, shuffle = TRUE,
                  verbose = 0L)
    # Node ids come from a session-wide counter and sort as strings
    # ("node_100" < "node_96"): order by the numeric id before dropping names.
    w   <- lapply(ggmlR:::.weight_tensors(m), ggml_backend_tensor_get_data)
    ids <- as.integer(sub("^node_([0-9]+).*$", "\\1", names(w)))
    w   <- unname(w[order(ids, names(w))])
    cc <- m$compilation
    ggml_backend_buffer_free(cc$buffer)
    ggml_free(cc$ctx_weights)
    ggml_backend_sched_free(cc$sched)
    ggml_backend_free(cc$backend)
    if (!is.null(cc$cpu_backend)) ggml_backend_free(cc$cpu_backend)
    w
  }
  w1 <- run(7L)
  expect_identical(run(7L), w1)
  expect_false(identical(run(8L), w1))
})
