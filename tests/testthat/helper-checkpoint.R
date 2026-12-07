# Shared by test-checkpoint.R and test-checkpoint-resume.R: the five epoch
# loops of ggml_fit(), each as (build, fit, predict).

ck_free <- function(m) {
  cc <- m$compilation
  if (!is.null(cc$buffer))      ggml_backend_buffer_free(cc$buffer)
  if (!is.null(cc$ctx_weights)) ggml_free(cc$ctx_weights)
  if (!is.null(cc$sched))       ggml_backend_sched_free(cc$sched)
  if (!is.null(cc$backend))     ggml_backend_free(cc$backend)
  if (!is.null(cc$cpu_backend)) ggml_backend_free(cc$cpu_backend)
}

ck_data <- function(n = 64L, p = 4L) {
  set.seed(31L)
  x <- matrix(runif(n * p), n, p)
  list(x = x, y = matrix(rowSums(x), ncol = 1L))
}

ck_gen <- function(x, y, bs) {
  i <- 0L; nb <- nrow(x) %/% bs
  function() {
    if (i >= nb) { i <<- 0L; return(NULL) }
    idx <- (i * bs + 1L):((i + 1L) * bs); i <<- i + 1L
    list(x[idx, , drop = FALSE], y[idx, , drop = FALSE])
  }
}

# The five epoch loops, each as (build, fit, predict). build() draws the
# initial weights from a fixed seed, so two builds start identical.
ck_cases <- function() {
  d <- ck_data()
  xa <- d$x[, 1:2]; xb <- d$x[, 3:4]
  seq_build <- function() {
    set.seed(41L)
    m <- ggml_model_sequential() |>
      ggml_layer_dense(8L, activation = "relu", input_shape = 4L) |>
      ggml_layer_dense(1L)
    ggml_compile(m, optimizer = "adam", loss = "mse", backend = "cpu")
  }
  fun_build <- function(kind) {
    set.seed(42L)
    if (kind == "multi_input") {
      a <- ggml_input(shape = 2L, name = "a"); b <- ggml_input(shape = 2L, name = "b")
      out <- ggml_layer_concatenate(list(a, b)) |>
        ggml_layer_dense(8L, activation = "relu") |> ggml_layer_dense(1L)
      return(ggml_compile(ggml_model(inputs = list(a, b), outputs = out),
                          optimizer = "adam", loss = "mse", backend = "cpu"))
    }
    inp <- ggml_input(shape = 4L)
    h <- inp |> ggml_layer_dense(8L, activation = "relu")
    outs <- switch(kind,
      multi_head = list(h |> ggml_layer_dense(1L, name = "p"),
                        h |> ggml_layer_dense(1L, name = "q")),
      dropout    = h |> ggml_layer_dropout(0.3, stochastic = TRUE) |>
                     ggml_layer_dense(1L),
      plain      = h |> ggml_layer_dense(1L))
    ggml_compile(ggml_model(inputs = inp, outputs = outs),
                 optimizer = "adam", loss = "mse", backend = "cpu")
  }
  # Defaults below, any of them overridden by ... (shuffle, validation_split,
  # resume, ...).
  fit <- function(m, epochs, callbacks, ...) {
    set.seed(43L)
    a <- list(...)
    base <- list(epochs = epochs, batch_size = 16L, verbose = 0L, shuffle = FALSE,
                 callbacks = callbacks)
    do.call(ggml_fit, c(list(m), base[setdiff(names(base), names(a))], a))
  }
  list(
    sequential = list(build = seq_build,
      fit = function(m, e, cb, ...) fit(m, e, cb, ..., x = d$x, y = d$y),
      pred = function(m) ggml_predict(m, d$x)),
    multi_head = list(build = function() fun_build("multi_head"),
      fit = function(m, e, cb, ...) fit(m, e, cb, ..., x = d$x, y = list(p = d$y, q = -d$y)),
      pred = function(m) ggml_predict(m, d$x)),
    dropout = list(build = function() fun_build("dropout"),
      fit = function(m, e, cb, ...) fit(m, e, cb, ..., x = d$x, y = d$y),
      pred = function(m) ggml_predict(m, d$x)),
    multi_input = list(build = function() fun_build("multi_input"),
      fit = function(m, e, cb, ...) fit(m, e, cb, ..., x = list(xa, xb), y = d$y),
      pred = function(m) ggml_predict(m, list(xa, xb))),
    seq_generator = list(build = seq_build,
      fit = function(m, e, cb, ...) fit(m, e, cb, ..., generator = ck_gen(d$x, d$y, 16L)),
      pred = function(m) ggml_predict(m, d$x)),
    fun_generator = list(build = function() fun_build("plain"),
      fit = function(m, e, cb, ...) fit(m, e, cb, ..., generator = ck_gen(d$x, d$y, 16L)),
      pred = function(m) ggml_predict(m, d$x)))
}

