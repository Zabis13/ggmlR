# Functional models trained from a generator: ggml_fit(model, generator = ),
# ggml_fit_generator(). The generator and the in-memory ggml_fit(x, y) share
# one R loop (nn_fit_rloop) and differ only in the batch source, so with the
# same batches in the same order they must produce the same weights.

gf_free <- function(m) {
  cc <- m$compilation
  if (!is.null(cc$buffer))      ggml_backend_buffer_free(cc$buffer)
  if (!is.null(cc$ctx_weights)) ggml_free(cc$ctx_weights)
  if (!is.null(cc$sched))       ggml_backend_sched_free(cc$sched)
  if (!is.null(cc$backend))     ggml_backend_free(cc$backend)
  if (!is.null(cc$cpu_backend)) ggml_backend_free(cc$cpu_backend)
}

gf_data <- function(n) {
  set.seed(42L)
  x1 <- matrix(runif(n * 4L), nrow = n)
  x2 <- matrix(runif(n * 3L), nrow = n)
  list(x1 = x1, x2 = x2,
       ya = cbind(rowSums(x1[, 1:2]) + x2[, 1], rowSums(x1[, 3:4]) - x2[, 2]),
       yb = matrix(rowSums(x1) * x2[, 3], ncol = 1L))
}

# Two inputs; one head ("out_a") or two ("out_a", "out_b").
gf_model <- function(two_heads = FALSE, dropout = FALSE, bn = FALSE) {
  i1 <- ggml_input(shape = 4L, name = "in1")
  i2 <- ggml_input(shape = 3L, name = "in2")
  h1 <- i1 |> ggml_layer_dense(8L, activation = "relu", name = "b1")
  h2 <- i2 |> ggml_layer_dense(8L, activation = "relu", name = "b2")
  t  <- ggml_layer_concatenate(list(h1, h2), axis = 0L) |>
    ggml_layer_dense(16L, activation = "relu", name = "trunk")
  if (dropout) t <- t |> ggml_layer_dropout(0.5, stochastic = TRUE, name = "dr")
  if (bn)      t <- t |> ggml_layer_batch_norm(name = "bn")
  outa <- t |> ggml_layer_dense(2L, name = "out_a")
  outs <- if (two_heads) list(outa, t |> ggml_layer_dense(1L, name = "out_b")) else outa
  set.seed(1L)
  ggml_compile(ggml_model(inputs = list(i1, i2), outputs = outs),
               optimizer = "adam", loss = "mse", backend = "cpu")
}

gf_single <- function() {
  inp <- ggml_input(shape = 4L, name = "in1")
  out <- inp |> ggml_layer_dense(16L, activation = "relu", name = "d1") |>
    ggml_layer_dense(2L, name = "out_a")
  set.seed(1L)
  ggml_compile(ggml_model(inputs = inp, outputs = out),
               optimizer = "adam", loss = "mse", backend = "cpu")
}

# A finite generator over rows 1..n in order, resetting itself at the end.
gf_gen <- function(make_batch, n, bs) {
  i <- 0L
  function() {
    if (i + bs > n) { i <<- 0L; return(NULL) }
    rows <- i + seq_len(bs)
    i <<- i + bs
    make_batch(rows)
  }
}

# Weights in a model-independent order. Node ids ("node_60/weight") come from a
# session-wide counter, so two builds of the same model differ in names, and a
# plain name sort puts "node_100" before "node_96". Order by the numeric id,
# then drop the names.
gf_weights <- function(m) {
  w   <- lapply(ggmlR:::.weight_tensors(m), ggml_backend_tensor_get_data)
  ids <- as.integer(sub("^node_([0-9]+).*$", "\\1", names(w)))
  unname(w[order(ids, names(w))])
}

# ============================================================================
# Equivalence with ggml_fit(x, y)
# ============================================================================

test_that("multi-input generator == ggml_fit(x, y) bit for bit (N multiple of batch)", {
  ggml_set_n_threads(2L)
  d <- gf_data(96L)

  m1 <- gf_model()
  m1 <- ggml_fit(m1, list(d$x1, d$x2), d$ya, epochs = 3L, batch_size = 16L,
                 shuffle = FALSE, verbose = 0L)
  m2 <- gf_model()
  g  <- gf_gen(function(r) list(inputs = list(d$x1[r, ], d$x2[r, ]),
                                labels = list(d$ya[r, ])), 96L, 16L)
  m2 <- ggml_fit(m2, generator = g, epochs = 3L, batch_size = 16L, verbose = 0L)

  expect_identical(gf_weights(m2), gf_weights(m1))
  expect_identical(m2$history$train_loss, m1$history$train_loss)
  expect_identical(m2$history$epochs, m1$history$epochs)
  gf_free(m1); gf_free(m2)
})

test_that("N with a remainder: ggml_fit(x, y) equals a generator over the whole batches", {
  ggml_set_n_threads(2L)
  d <- gf_data(101L)

  m1 <- gf_model()
  m1 <- ggml_fit(m1, list(d$x1, d$x2), d$ya, epochs = 2L, batch_size = 16L,
                 shuffle = FALSE, verbose = 0L)
  m2 <- gf_model()
  g  <- gf_gen(function(r) list(inputs = list(d$x1[r, ], d$x2[r, ]),
                                labels = list(d$ya[r, ])), 96L, 16L)
  m2 <- ggml_fit(m2, generator = g, epochs = 2L, batch_size = 16L, verbose = 0L)

  expect_identical(gf_weights(m2), gf_weights(m1))
  gf_free(m1); gf_free(m2)
})

test_that("multi-output: named labels in any order == ggml_fit(x, list(y)), with validation", {
  ggml_set_n_threads(2L)
  d  <- gf_data(96L)
  tr <- 1:48; va <- 49:96   # split 0.5: exact in ggml_fit's fraction arithmetic

  m1 <- gf_model(two_heads = TRUE)
  m1 <- ggml_fit(m1, list(d$x1[tr, ], d$x2[tr, ]),
                 list(out_a = d$ya[tr, ], out_b = d$yb[tr, , drop = FALSE]),
                 validation_data = list(list(d$x1[va, ], d$x2[va, ]),
                                        list(out_a = d$ya[va, ],
                                             out_b = d$yb[va, , drop = FALSE])),
                 epochs = 2L, batch_size = 16L, shuffle = FALSE, verbose = 0L)

  mk <- function(off) function(r) {
    r <- off + r
    # Reversed label order: matched by name, not position.
    list(inputs = list(d$x1[r, ], d$x2[r, ]),
         labels = list(out_b = d$yb[r, , drop = FALSE], out_a = d$ya[r, ]))
  }
  m2 <- gf_model(two_heads = TRUE)
  m2 <- ggml_fit(m2, generator = gf_gen(mk(0L), 48L, 16L),
                 validation_generator = gf_gen(mk(48L), 48L, 16L),
                 epochs = 2L, batch_size = 16L, verbose = 0L)

  expect_identical(gf_weights(m2), gf_weights(m1))
  expect_identical(names(m2$history), names(m1$history))
  for (k in names(m1$history)) {
    expect_identical(m2$history[[k]], m1$history[[k]], label = k)
  }
  expect_true(all(is.finite(m2$history$val_out_b_loss)))
  gf_free(m1); gf_free(m2)
})

test_that("single-input generator matches ggml_fit(x, y) on the dataset path", {
  # Different loops (ggml_opt_epoch vs the R loop), same batches in the same
  # order: equal up to float rounding.
  ggml_set_n_threads(2L)
  d <- gf_data(96L)

  m1 <- gf_single()
  m1 <- ggml_fit(m1, d$x1, d$ya, epochs = 2L, batch_size = 16L,
                 shuffle = FALSE, verbose = 0L)
  m2 <- gf_single()
  m2 <- ggml_fit_generator(m2, gf_gen(function(r) list(d$x1[r, ], d$ya[r, ]),
                                      96L, 16L),
                           epochs = 2L, batch_size = 16L, verbose = 0L)

  w1 <- gf_weights(m1); w2 <- gf_weights(m2)
  for (k in seq_along(w1)) expect_equal(w2[[k]], w1[[k]], tolerance = 1e-6)
  expect_equal(m2$history$train_loss, m1$history$train_loss, tolerance = 1e-6)
  gf_free(m1); gf_free(m2)
})

test_that("stochastic dropout through a generator: set.seed reproduces, masks act", {
  ggml_set_n_threads(2L)
  d <- gf_data(64L)
  run <- function(seed) {
    m <- gf_model(dropout = TRUE)
    g <- gf_gen(function(r) list(inputs = list(d$x1[r, ], d$x2[r, ]),
                                 labels = list(d$ya[r, ])), 64L, 16L)
    set.seed(seed)
    m <- ggml_fit(m, generator = g, epochs = 2L, batch_size = 16L, verbose = 0L)
    w <- gf_weights(m); gf_free(m); w
  }
  w1 <- run(3L)
  expect_identical(run(3L), w1)
  expect_false(identical(run(4L), w1))
})

# ============================================================================
# Epoch numbering (initial_epoch)
# ============================================================================

test_that("initial_epoch shifts callbacks, LR schedules and history like a continuous run", {
  ggml_set_n_threads(2L)
  d <- gf_data(32L)
  rec <- function(env) list(on_epoch_begin = function(epoch, logs, state) {
    env$epochs <- c(env$epochs, epoch)
    env$lr     <- c(env$lr, ggmlR:::.ggml_sched_get_lr(state))
  })
  run <- function(initial_epoch, epochs) {
    env <- new.env(); env$epochs <- integer(0); env$lr <- numeric(0)
    m <- gf_model()
    g <- gf_gen(function(r) list(inputs = list(d$x1[r, ], d$x2[r, ]),
                                 labels = list(d$ya[r, ])), 32L, 16L)
    m <- ggml_fit(m, generator = g, epochs = epochs, batch_size = 16L,
                  initial_epoch = initial_epoch, verbose = 0L,
                  callbacks = list(ggml_schedule_cosine_decay(), rec(env)))
    h <- m$history$epochs
    gf_free(m)
    list(epochs = env$epochs, lr = env$lr, hist = h)
  }
  full    <- run(0L, 4L)
  resumed <- run(2L, 2L)
  expect_identical(full$epochs, 1:4)
  expect_identical(resumed$epochs, 3:4)
  expect_identical(resumed$hist, 3:4)
  expect_equal(resumed$lr, full$lr[3:4])
})

# ============================================================================
# Contract errors
# ============================================================================

test_that("labels: every output needs one; unknown names and widths are reported", {
  ggml_set_n_threads(2L)
  d <- gf_data(16L)
  m <- gf_model(two_heads = TRUE)
  x <- list(d$x1, d$x2)
  fit1 <- function(b) ggml_fit(m, generator = function() b, steps_per_epoch = 1L,
                               batch_size = 16L, verbose = 0L)

  expect_error(fit1(list(inputs = x, labels = list(out_a = d$ya))),
               "missing: out_b")
  expect_error(fit1(list(inputs = x, labels = list(d$ya))),
               "missing: out_b")
  expect_error(fit1(list(inputs = x, labels = list(out_a = d$ya, out_c = d$yb))),
               "out_c match no model output")
  expect_error(fit1(list(inputs = x, labels = list(out_a = d$ya[, 1], out_b = d$yb))),
               "1 column\\(s\\), the output has 2.*one-hot")
  gf_free(m)
})

test_that("inputs, rows, types, NA and batch size are checked per batch", {
  ggml_set_n_threads(2L)
  d <- gf_data(16L)
  m <- gf_model()
  fit1 <- function(b) ggml_fit(m, generator = function() b, steps_per_epoch = 1L,
                               batch_size = 16L, verbose = 0L)
  y <- list(d$ya)

  expect_error(fit1(list(inputs = list(d$x1), labels = y)), "1 input\\(s\\) for a model with 2")
  expect_error(fit1(list(inputs = list(d$x1, d$x2[1:8, ]), labels = y)),
               "input 'in2' has 8 row")
  expect_error(fit1(list(inputs = list(d$x1, d$x2[, 1:2]), labels = y)),
               "2 value\\(s\\) per sample, the model input takes 3")
  x_na <- d$x1; x_na[3, 2] <- NaN
  expect_error(fit1(list(inputs = list(x_na, d$x2), labels = y)), "NA/NaN")
  expect_error(fit1(list(inputs = list(d$x1, d$x2),
                         labels = list(matrix("a", 16, 2)))), "must be numeric")
  expect_error(fit1(list(inputs = list(d$x1[1:10, ], d$x2[1:10, ]),
                         labels = list(d$ya[1:10, ]))),
               "has 10 sample\\(s\\) but the graph was built for exactly 16")
  gf_free(m)
})

test_that("a finite generator that ends early is reported with its step", {
  ggml_set_n_threads(2L)
  d <- gf_data(48L)
  m <- gf_model()
  g <- gf_gen(function(r) list(inputs = list(d$x1[r, ], d$x2[r, ]),
                               labels = list(d$ya[r, ])), 48L, 16L)
  expect_error(ggml_fit(m, generator = g, steps_per_epoch = 4L,
                        batch_size = 16L, verbose = 0L),
               "returned NULL at step 4 of 4 in epoch 1")
  gf_free(m)
})

test_that("dataset-only arguments and batch_norm are refused; generator errors propagate", {
  ggml_set_n_threads(2L)
  d <- gf_data(16L)
  m <- gf_model()
  g <- function() list(inputs = list(d$x1, d$x2), labels = list(d$ya))

  expect_error(ggml_fit(m, generator = g, validation_split = 0.2), "validation_generator")
  expect_error(ggml_fit(m, list(d$x1, d$x2), d$ya, generator = g), "not both")
  expect_error(ggml_fit(m, generator = g, sample_weight = runif(16)), "sample_weight")
  expect_error(ggml_fit_generator(m, g, steps_per_epoch = 1L, batch_size = 16L,
                                  calibration_steps = 1L), "calibration")

  # An error inside the generator reaches the caller as it is, and the model
  # still trains afterwards (the failed call released what it allocated).
  expect_error(ggml_fit(m, generator = function() stop("boom from generator"),
                        steps_per_epoch = 1L, batch_size = 16L, verbose = 0L),
               "boom from generator")
  m <- ggml_fit(m, generator = g, steps_per_epoch = 1L, batch_size = 16L,
                verbose = 0L)
  expect_true(is.finite(m$history$train_loss))
  gf_free(m)

  mb <- gf_model(bn = TRUE)
  expect_error(ggml_fit(mb, generator = g, steps_per_epoch = 1L, batch_size = 16L,
                        verbose = 0L), "batch_norm")
  gf_free(mb)
})

test_that("multi-output ggml_predict returns a list named after the heads", {
  ggml_set_n_threads(2L)
  d <- gf_data(20L)   # 20 rows: not a multiple of batch_size, padding trimmed
  m <- gf_model(two_heads = TRUE)
  p <- ggml_predict(m, list(d$x1, d$x2), batch_size = 8L)
  expect_type(p, "list")
  expect_identical(names(p), c("out_a", "out_b"))
  expect_identical(dim(p$out_a), c(20L, 2L))
  expect_identical(dim(p$out_b), c(20L, 1L))
  gf_free(m)
})
