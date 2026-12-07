# Image augmentation: ggml_augment_* functions and ggml_fit(augment = ).

aug_cleanup <- function(model) {
  ggml_backend_sched_free(model$compilation$sched)
  ggml_backend_free(model$compilation$backend)
  if (!is.null(model$compilation$cpu_backend)) {
    ggml_backend_free(model$compilation$cpu_backend)
  }
}

aug_imgs <- function(n = 5L, h = 4L, w = 4L, ch = 2L, seed = 1L) {
  set.seed(seed)
  array(runif(n * h * w * ch), c(n, h, w, ch))
}

# ---- functions ----------------------------------------------------------------

test_that("flip: p = 1 reverses the axis, p = 0 is the identity", {
  x <- aug_imgs()
  expect_identical(ggml_augment_flip(x, p = 1), x[, , 4:1, , drop = FALSE])
  expect_identical(ggml_augment_flip(x, horizontal = FALSE, vertical = TRUE, p = 1),
                   x[, 4:1, , , drop = FALSE])
  expect_identical(ggml_augment_flip(x, p = 0), x)
  expect_identical(ggml_augment_flip(x, vertical = TRUE, p = 0), x)
  xi <- array(1:16, c(1, 4, 4, 1))
  expect_identical(storage.mode(ggml_augment_flip(xi, p = 1)), "integer")
})

test_that("flip: per sample, reproducible with set.seed", {
  x <- aug_imgs(n = 200L)
  set.seed(3); a <- ggml_augment_flip(x)
  set.seed(3); b <- ggml_augment_flip(x)
  expect_identical(a, b)
  flipped <- vapply(seq_len(200L), function(i)
    identical(a[i, , , ], x[i, , 4:1, ]), logical(1))
  expect_true(any(flipped) && any(!flipped))
})

test_that("crop: padding 0 is the identity, otherwise a zero-padded shift", {
  x <- aug_imgs(n = 6L)
  expect_identical(ggml_augment_crop(x, padding = 0), x)
  set.seed(9); y <- ggml_augment_crop(x, padding = 1)
  expect_identical(dim(y), dim(x))
  # Replay the documented draws and build the expected result by hand.
  set.seed(9)
  dy <- sample.int(3L, 6L, replace = TRUE) - 1L
  dx <- sample.int(3L, 6L, replace = TRUE) - 1L
  for (i in 1:6) {
    p <- array(0, c(6, 6, 2)); p[2:5, 2:5, ] <- x[i, , , ]
    expect_identical(y[i, , , ], p[dy[i] + 1:4, dx[i] + 1:4, ])
  }
})

test_that("rotate: direction fixed on an asymmetric image", {
  x <- array(matrix(1:4, 2, byrow = TRUE), c(1, 2, 2, 1))   # [[1, 2], [3, 4]]
  r <- function(k) ggml_augment_rotate(x, k = k)[1, , , 1]
  expect_identical(r(0L), matrix(1:4, 2, byrow = TRUE))
  expect_identical(r(1L), matrix(c(2L, 4L, 1L, 3L), 2, byrow = TRUE))
  expect_identical(r(2L), matrix(c(4L, 3L, 2L, 1L), 2, byrow = TRUE))
  expect_identical(r(3L), matrix(c(3L, 1L, 4L, 2L), 2, byrow = TRUE))
  # Four quarter turns are the identity; three ones equal one k = 3.
  y <- aug_imgs(n = 3L, h = 3L, w = 3L)
  z <- y; for (i in 1:4) z <- ggml_augment_rotate(z, k = 1L)
  expect_identical(z, y)
})

test_that("rotate: k drawn per sample; non-square only k in {0, 2}", {
  x <- aug_imgs(n = 200L, h = 3L, w = 3L)
  set.seed(4); y <- ggml_augment_rotate(x)
  kinds <- vapply(seq_len(200L), function(i) {
    for (k in 0:3) if (identical(y[i, , , , drop = FALSE],
                                 ggml_augment_rotate(x[i, , , , drop = FALSE], k = k))) return(k)
    NA_integer_
  }, integer(1))
  expect_false(anyNA(kinds))
  expect_setequal(unique(kinds), 0:3)

  ns <- aug_imgs(n = 2L, h = 3L, w = 5L)
  expect_error(ggml_augment_rotate(ns), "would change the shape")
  expect_error(ggml_augment_rotate(ns, k = 1L), "would change the shape")
  expect_identical(dim(ggml_augment_rotate(ns, k = c(0L, 2L))), dim(ns))
})

test_that("augmenter keeps the order; inputs are validated", {
  f <- ggml_augmenter(function(x) x * 2, function(x) x + 1)
  x <- aug_imgs(n = 2L)
  expect_identical(f(x), x * 2 + 1)
  expect_error(ggml_augmenter(1), "must be a function")
  expect_error(ggml_augment_flip(matrix(1, 2, 2)), "array \\[N, H, W, C\\]")
  expect_error(ggml_augment_crop(x, padding = -1), "whole number")
  expect_error(ggml_augment_rotate(x, k = 5L), "quarter turns")
})

test_that("C layout change: gather/scatter match aperm; other values untouched", {
  x <- aug_imgs(n = 6L, h = 3L, w = 4L, ch = 2L)
  extra <- 5L                                    # a second input's values per sample
  img <- matrix(as.vector(aperm(x, c(3, 2, 4, 1))), 3 * 4 * 2, 6)
  flat <- as.vector(rbind(img, matrix(runif(extra * 6), extra, 6)))
  stride <- 3 * 4 * 2 + extra
  idx <- c(5L, 2L, 4L)
  # identity: the same vector back, the original not modified
  f0 <- flat
  expect_identical(ggmlR:::.aug_epoch_flat(flat, stride, c(3, 4, 2), idx, identity), flat)
  expect_identical(flat, f0)
  # the slice augment sees is x[sort(idx), , , ] in R layout
  got <- NULL
  ggmlR:::.aug_epoch_flat(flat, stride, c(3, 4, 2), idx, function(a) { got <<- a; a })
  expect_identical(got, x[sort(idx), , , , drop = FALSE])
  # a change lands only in those samples' image values
  out <- ggmlR:::.aug_epoch_flat(flat, stride, c(3, 4, 2), idx, function(a) a + 1)
  d <- matrix(out - flat, stride, 6)
  expect_true(all(d[1:24, sort(idx)] == 1))
  expect_true(all(d[1:24, -idx] == 0))
  expect_true(all(d[25:stride, ] == 0))
})

test_that("crop and rotate keep integer arrays integer", {
  xi <- array(1:32, c(2, 4, 4, 1))
  expect_identical(storage.mode(ggml_augment_crop(xi, padding = 1)), "integer")
  expect_identical(storage.mode(ggml_augment_rotate(xi, k = 1L)), "integer")
})

# ---- ggml_fit(augment = ) -------------------------------------------------------

aug_model <- function(seed = 1L) {
  set.seed(seed)
  m <- ggml_model_sequential() |>
    ggml_layer_conv_2d(2L, c(3L, 3L), activation = "relu",
                       input_shape = c(6L, 6L, 1L)) |>
    ggml_layer_flatten() |>
    ggml_layer_dense(2L)
  ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
}

aug_xy <- function(n = 32L) {
  set.seed(21)
  x <- array(runif(n * 36), c(n, 6, 6, 1))
  x[, 1, 1, 1] <- seq_len(n)          # a marker: which sample is which
  y <- cbind(apply(x, 1, mean), x[, 3, 3, 1])
  list(x = x, y = y)
}

aug_fit <- function(augment = NULL, epochs = 2L, seed = 5L, d = aug_xy()) {
  force(d)   # aug_xy() seeds the RNG itself: evaluate it before set.seed(seed)
  ggml_set_n_threads(2L)
  m <- aug_model()
  set.seed(seed)
  m <- ggml_fit(m, d$x, d$y, epochs = epochs, batch_size = 8L,
                validation_split = 0.25, verbose = 0L, augment = augment)
  out <- list(w = lapply(ggmlR:::.weight_tensors(m), ggml_backend_tensor_get_data),
              loss = unlist(m$history$train_loss),
              val  = unlist(m$history$val_loss))
  aug_cleanup(m)
  out
}

test_that("augment = identity matches no augment bit for bit (with a val split)", {
  expect_identical(aug_fit(identity), aug_fit(NULL))
})

test_that("augment sees exactly the training rows, once per epoch, same split", {
  d <- aug_xy()
  seen <- list()
  f <- function(x) { seen[[length(seen) + 1L]] <<- x[, 1, 1, 1]; x }
  aug_fit(f, epochs = 3L, d = d)
  expect_length(seen, 3L)
  for (s in seen) {
    expect_length(s, 24L)                     # 32 rows, 25% validation
    expect_identical(sort(s), sort(seen[[1]]))
  }
  expect_false(anyDuplicated(seen[[1]]) > 0L)
  expect_true(all(seen[[1]] %in% seq_len(32L)))
})

test_that("augment changes training and set.seed reproduces it", {
  flip <- function(x) ggml_augment_flip(x)
  a <- aug_fit(flip)
  expect_identical(aug_fit(flip), a)
  expect_false(identical(a$w, aug_fit(NULL)$w))
  # The first epoch does not depend on how many follow.
  expect_identical(aug_fit(flip, epochs = 1L)$loss, a$loss[1L])
})

test_that("the user's array is left as it was", {
  d <- aug_xy(); x0 <- d$x
  aug_fit(function(x) x * 0, d = d)
  expect_identical(d$x, x0)
})

test_that("augment's result is checked before the upload", {
  expect_error(aug_fit(function(x) x[-1, , , , drop = FALSE]), "same shape")
  expect_error(aug_fit(function(x) { storage.mode(x) <- "integer"; x }),
               "storage mode")
  expect_error(aug_fit(function(x) as.vector(x)), "same shape")
})

test_that("augment is refused where it cannot apply", {
  set.seed(1)
  m <- ggml_model_sequential() |> ggml_layer_dense(2L, input_shape = 4L)
  m <- ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
  expect_error(ggml_fit(m, matrix(runif(32), 8, 4), matrix(runif(16), 8, 2),
                        verbose = 0L, augment = identity), "image inputs")
  expect_error(ggml_fit(m, generator = function() NULL, augment = identity),
               "inside the generator")
  aug_cleanup(m)
  m <- aug_model()
  expect_error(ggml_fit(m, aug_xy()$x, aug_xy()$y, verbose = 0L, augment = 1),
               "must be a function")
  aug_cleanup(m)
})

test_that("functional single-input: identity is bit-exact, called per epoch", {
  ggml_set_n_threads(2L)
  d <- aug_xy()
  run <- function(augment) {
    set.seed(1)
    inp <- ggml_input(shape = c(6L, 6L, 1L))
    out <- inp |> ggml_layer_conv_2d(2L, c(3L, 3L), activation = "relu") |>
      ggml_layer_flatten() |> ggml_layer_dense(2L)
    m <- ggml_model(inputs = inp, outputs = out)
    m <- ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
    set.seed(5)
    m <- ggml_fit(m, d$x, d$y, epochs = 2L, batch_size = 8L,
                  validation_split = 0.25, verbose = 0L, augment = augment)
    w <- unlist(m$history$train_loss)
    aug_cleanup(m)
    w
  }
  n <- 0L
  counted <- function(x) { n <<- n + 1L; x }
  expect_identical(run(counted), run(NULL))
  expect_identical(n, 2L)
})
