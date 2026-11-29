# Initial weights come from the model's init_seed.
#
# Before this, a compiled but untrained model drew fresh glorot/he weights from
# the global RNG on every graph build: two ggml_predict() calls disagreed (max
# |d| ~1.2 in test-nn-transformer-block.R), and each call moved the caller's
# RNG. Now every build of an untrained model -- predict, evaluate, the start of
# fit -- initializes from init_seed and restores the global RNG afterwards.

init_seed_data <- function(n = 40L) {
  set.seed(123L)
  x <- matrix(rnorm(n * 6L), n, 6L)
  y <- matrix(0, n, 2L)
  y[cbind(seq_len(n), ifelse(x[, 1] > 0, 1L, 2L))] <- 1
  list(x = x, y = y)
}

build_fun <- function() {
  inp <- ggml_input(shape = 6L)
  out <- inp |> ggml_layer_dense(8L, activation = "relu") |>
    ggml_layer_dense(2L, activation = "softmax")
  ggml_compile(ggml_model(inp, out), optimizer = "adam",
               loss = "categorical_crossentropy", backend = "cpu")
}

build_seq <- function() {
  m <- ggml_model_sequential() |>
    ggml_layer_dense(8L, activation = "relu", input_shape = 6L) |>
    ggml_layer_dense(2L, activation = "softmax")
  ggml_compile(m, optimizer = "adam", loss = "categorical_crossentropy",
               backend = "cpu")
}

for (kind in c("functional", "sequential")) {
  build <- if (kind == "functional") build_fun else build_seq

  test_that(paste0(kind, ": an untrained model predicts the same twice"), {
    d <- init_seed_data()
    m <- build()
    expect_false(is.null(m$init_seed))
    p1 <- ggml_predict(m, d$x, batch_size = 8L)
    p2 <- ggml_predict(m, d$x, batch_size = 8L)
    expect_identical(p1, p2)
    # and a different batch layout sees the same weights
    p3 <- ggml_predict(m, d$x, batch_size = 5L)
    expect_equal(p1, p3, tolerance = 1e-6)
  })

  test_that(paste0(kind, ": predict leaves the global RNG (state and kind) untouched"), {
    d <- init_seed_data()
    m <- build()
    old_kind <- RNGkind()
    on.exit(do.call(RNGkind, as.list(old_kind)), add = TRUE)
    RNGkind("L'Ecuyer-CMRG")
    set.seed(42L)
    seed_before <- get(".Random.seed", envir = globalenv())
    # RNGkind() has 3 components in older R and 4 in newer (binomial kind), so
    # compare against what it reports here rather than a hand-built vector.
    kind_before <- RNGkind()
    invisible(ggml_predict(m, d$x, batch_size = 8L))
    invisible(ggml_evaluate(m, d$x, d$y, batch_size = 8L))
    expect_identical(RNGkind(), kind_before)
    expect_identical(RNGkind()[1], "L'Ecuyer-CMRG")
    expect_identical(get(".Random.seed", envir = globalenv()), seed_before)
  })

  test_that(paste0(kind, ": predict before fit does not change where fit starts"), {
    # Two copies of one model share init_seed. One is predicted first, the
    # other is not; with shuffle off both fits start from the same weights and
    # must end identical. A model with a different seed must not.
    d  <- init_seed_data()
    m  <- build()
    ma <- m; mb <- m
    invisible(ggml_predict(ma, d$x, batch_size = 8L))
    ma <- ggml_fit(ma, d$x, d$y, epochs = 2L, batch_size = 8L,
                   shuffle = FALSE, verbose = 0L)
    mb <- ggml_fit(mb, d$x, d$y, epochs = 2L, batch_size = 8L,
                   shuffle = FALSE, verbose = 0L)
    expect_equal(ggml_predict(ma, d$x, batch_size = 8L),
                 ggml_predict(mb, d$x, batch_size = 8L), tolerance = 1e-6)

    mc <- m
    mc$init_seed <- if (m$init_seed > 1L) m$init_seed - 1L else 2L
    mc <- ggml_fit(mc, d$x, d$y, epochs = 2L, batch_size = 8L,
                   shuffle = FALSE, verbose = 0L)
    expect_false(isTRUE(all.equal(ggml_predict(ma, d$x, batch_size = 8L),
                                  ggml_predict(mc, d$x, batch_size = 8L))))
  })

  test_that(paste0(kind, ": init_seed survives save/load; old files get one stored"), {
    d <- init_seed_data()
    m <- build()
    p0 <- ggml_predict(m, d$x, batch_size = 8L)
    f <- tempfile(fileext = ".rds"); on.exit(unlink(f), add = TRUE)
    ggml_save_model(m, f)
    ml <- ggml_load_model(f, backend = "cpu")
    expect_identical(ml$init_seed, m$init_seed)
    expect_equal(ggml_predict(ml, d$x, batch_size = 8L), p0, tolerance = 1e-6)

    # A file written before init_seed existed: the loaded model must carry a
    # seed, so that its own predictions agree with each other.
    raw <- readRDS(f); raw$init_seed <- NULL; saveRDS(raw, f)
    mo <- ggml_load_model(f, backend = "cpu")
    expect_false(is.null(mo$init_seed))
    expect_identical(ggml_predict(mo, d$x, batch_size = 8L),
                     ggml_predict(mo, d$x, batch_size = 8L))
  })
}

test_that("set.seed() before building the model makes the initial weights reproducible", {
  d <- init_seed_data()
  set.seed(7L); m1 <- build_fun()
  set.seed(7L); m2 <- build_fun()
  expect_identical(m1$init_seed, m2$init_seed)
  expect_identical(ggml_predict(m1, d$x, batch_size = 8L),
                   ggml_predict(m2, d$x, batch_size = 8L))
})
