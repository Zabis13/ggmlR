# ggml_trainer() checkpoint/resume: $opt_state() / $set_opt_state().
# "Interrupted and resumed" must equal "one uninterrupted run": bit for bit on
# the CPU, within a tolerance on Vulkan (reduction order may differ).

os_cleanup <- function(model) {
  ggml_backend_sched_free(model$compilation$sched)
  ggml_backend_free(model$compilation$backend)
  if (!is.null(model$compilation$cpu_backend)) {
    ggml_backend_free(model$compilation$cpu_backend)
  }
}

os_data <- function(n = 64L, nfeat = 4L, seed = 1L) {
  set.seed(seed)
  x <- matrix(runif(n * nfeat), nrow = n, ncol = nfeat)
  y <- matrix(0, nrow = n, ncol = 2L)
  for (i in seq_len(n)) y[i, if (sum(x[i, ]) > nfeat / 2) 1L else 2L] <- 1
  list(x = x, y = y)
}

# No dropout: masks come from R's RNG, which the state does not carry.
os_model <- function(backend, seed = 1L, units = 8L, optimizer = "adam",
                     weight_decay = 0) {
  set.seed(seed)   # weights are drawn at compile time
  m <- ggml_model_sequential() |>
    ggml_layer_dense(units, activation = "relu") |>
    ggml_layer_dense(2, activation = "softmax")
  m$input_shape <- 4L
  ggml_compile(m, optimizer = optimizer, loss = "categorical_crossentropy",
               backend = backend, weight_decay = weight_decay)
}

# Steps `from`..`to` over four fixed batches of 16; returns the losses.
os_steps <- function(tr, d, from, to) {
  vapply(from:to, function(i) {
    j <- (i - 1L) %% 4L
    idx <- (j * 16L + 1L):(j * 16L + 16L)
    tr$step(d$x[idx, , drop = FALSE], d$y[idx, , drop = FALSE])
  }, numeric(1))
}

os_weights <- function(tr) {
  m <- tr$model()
  lapply(ggmlR:::.weight_tensors(m), ggml_backend_tensor_get_data)
}

# Continuous 2N steps vs N steps + checkpoint through files + N steps.
os_resume_case <- function(backend, n = 6L, nbatch_logical = NULL) {
  ggml_set_n_threads(2L)
  d <- os_data()

  m_a <- os_model(backend)
  tr_a <- ggml_trainer(m_a, batch_size = 16L, nbatch_logical = nbatch_logical)
  loss_a <- os_steps(tr_a, d, 1L, 2L * n)
  w_a <- os_weights(tr_a)
  st_a <- tr_a$opt_state()
  tr_a$free()

  m_b <- os_model(backend)
  tr_b <- ggml_trainer(m_b, batch_size = 16L, nbatch_logical = nbatch_logical)
  loss_b1 <- os_steps(tr_b, d, 1L, n)
  f_model <- tempfile(fileext = ".rds")
  f_opt   <- tempfile(fileext = ".rds")
  on.exit(unlink(c(f_model, f_opt)), add = TRUE)
  ggml_save_model(tr_b$model(), f_model)
  saveRDS(tr_b$opt_state(), f_opt)
  tr_b$free()

  m_c <- ggml_load_model(f_model, backend = backend)
  tr_c <- ggml_trainer(m_c, batch_size = 16L, nbatch_logical = nbatch_logical)
  tr_c$set_opt_state(readRDS(f_opt))
  loss_c <- os_steps(tr_c, d, n + 1L, 2L * n)
  w_c <- os_weights(tr_c)
  st_c <- tr_c$opt_state()
  tr_c$free()

  os_cleanup(m_a); os_cleanup(m_b); os_cleanup(m_c)
  list(loss_a = loss_a, loss_r = c(loss_b1, loss_c),
       w_a = w_a, w_c = w_c, st_a = st_a, st_c = st_c)
}

test_that("$opt_state() reports Adam's moments by parameter name", {
  ggml_set_n_threads(2L)
  d <- os_data()
  m <- os_model("cpu")
  tr <- ggml_trainer(m, batch_size = 16L)
  st0 <- tr$opt_state()
  expect_s3_class(st0, "ggml_opt_state")
  expect_identical(st0$iter, 1)
  expect_type(st0$iter, "double")
  expect_true(all(vapply(st0$params, function(p) all(p$m == 0 & p$v == 0), logical(1))))
  expect_false(anyDuplicated(names(st0$params)) > 0L)
  expect_true(all(nzchar(names(st0$params))))

  os_steps(tr, d, 1L, 3L)
  st <- tr$opt_state()
  expect_identical(st$iter, 4)
  expect_true(any(vapply(st$params, function(p) any(p$m != 0), logical(1))))
  for (p in st$params) {
    expect_length(p$m, prod(p$ne))
    expect_length(p$v, prod(p$ne))
  }
  tr$free()
  os_cleanup(m)
})

test_that("resume on the CPU equals the uninterrupted run bit for bit", {
  r <- os_resume_case("cpu")
  expect_identical(r$loss_r, r$loss_a)
  expect_identical(r$w_c, r$w_a)
  expect_identical(r$st_c, r$st_a)
})

test_that("resume with gradient accumulation, saved on a period boundary", {
  # nbatch_logical 32 / batch 16: period 2, n = 6 steps ends on a boundary.
  r <- os_resume_case("cpu", n = 6L, nbatch_logical = 32L)
  expect_identical(r$loss_r, r$loss_a)
  expect_identical(r$w_c, r$w_a)
  expect_identical(r$st_c$iter, r$st_a$iter)
})

test_that("resume on Vulkan matches the uninterrupted run within tolerance", {
  if (!ggml_vulkan_available() || ggml_vulkan_device_count() < 1L)
    skip("Vulkan not available")
  r <- os_resume_case("vulkan")
  expect_equal(r$loss_r, r$loss_a, tolerance = 1e-5)
  expect_equal(r$w_c, r$w_a, tolerance = 1e-5)
  expect_identical(r$st_c$iter, r$st_a$iter)
})

test_that("opt_state round-trips the learning rate; state lr wins over set_lr", {
  ggml_set_n_threads(2L)
  m <- os_model("cpu")
  tr <- ggml_trainer(m, batch_size = 16L)
  tr$set_lr(0.005)
  st <- tr$opt_state()
  expect_equal(st$lr, 0.005, tolerance = 1e-7)
  tr$set_lr(0.1)
  tr$set_opt_state(st)
  expect_equal(tr$opt_state()$lr, st$lr)
  tr$free()
  os_cleanup(m)
})

# ---- refusals: nothing is written ------------------------------------------

os_refuse <- function(mutate, pattern, model_args = list()) {
  ggml_set_n_threads(2L)
  d <- os_data()
  m <- os_model("cpu")
  tr <- ggml_trainer(m, batch_size = 16L)
  os_steps(tr, d, 1L, 2L)
  st <- tr$opt_state()

  m2 <- do.call(os_model, c(list(backend = "cpu"), model_args))
  tr2 <- ggml_trainer(m2, batch_size = 16L)
  before <- tr2$opt_state()
  expect_error(tr2$set_opt_state(mutate(st)), pattern)
  expect_identical(tr2$opt_state(), before)   # all or nothing

  tr$free(); tr2$free()
  os_cleanup(m); os_cleanup(m2)
}

test_that("a renamed parameter is refused", {
  os_refuse(function(st) {
    names(st$params)[1L] <- "no_such_param"
    st
  }, "parameter names differ")
})

test_that("a missing parameter is refused (no partial load)", {
  os_refuse(function(st) {
    st$params[[length(st$params)]] <- NULL
    st
  }, "Missing in the state")
})

test_that("a duplicated parameter name is refused", {
  os_refuse(function(st) {
    names(st$params)[2L] <- names(st$params)[1L]
    st
  }, "duplicated parameter names")
})

test_that("a different shape is refused", {
  os_refuse(identity, "has shape", model_args = list(units = 6L))
})

test_that("a different type is refused", {
  os_refuse(function(st) {
    st$params[[1L]]$type <- "f16"
    st
  }, "has type")
})

test_that("a wrong element count is refused", {
  os_refuse(function(st) {
    st$params[[1L]]$m <- st$params[[1L]]$m[-1L]
    st
  }, "moments must be double vectors")
})

test_that("different Adam hyperparameters are refused", {
  os_refuse(identity, "hyperparameters differ",
            model_args = list(weight_decay = 0.01))
})

test_that("a different optimizer is refused", {
  os_refuse(identity, "optimizer 'adamw'", model_args = list(optimizer = "sgd"))
})

test_that("mid-period (opt_i > 0) both get and set are refused", {
  ggml_set_n_threads(2L)
  d <- os_data()
  m <- os_model("cpu")
  tr <- ggml_trainer(m, batch_size = 16L, nbatch_logical = 32L)
  st <- tr$opt_state()                 # boundary: fine
  os_steps(tr, d, 1L, 1L)              # half of a period of 2
  expect_error(tr$opt_state(), "gradient-accumulation period")
  expect_error(tr$set_opt_state(st), "gradient-accumulation period")
  os_steps(tr, d, 2L, 2L)              # back on the boundary
  expect_s3_class(tr$opt_state(), "ggml_opt_state")
  tr$free()
  os_cleanup(m)
})
