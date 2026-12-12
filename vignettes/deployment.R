## ----setup, include=FALSE-----------------------------------------------------
# Executed locally (NOT_CRAN=true); skipped on CRAN to avoid the
# "CPU time > elapsed" vignette NOTE from the CPU fallback.
knitr::opts_chunk$set(
  collapse = TRUE,
  comment  = "#>",
  eval     = identical(Sys.getenv("NOT_CRAN"), "true") &&
             requireNamespace("plumber", quietly = TRUE) &&
             requireNamespace("vetiver", quietly = TRUE) &&
             requireNamespace("bundle", quietly = TRUE) &&
             requireNamespace("pins", quietly = TRUE) &&
             requireNamespace("jsonlite", quietly = TRUE)
)

## -----------------------------------------------------------------------------
library(ggmlR)
set.seed(1)
x <- as.matrix(iris[, 1:4])
y <- model.matrix(~ Species - 1, iris)

model <- ggml_model_sequential() |>
  ggml_layer_dense(16L, activation = "relu", input_shape = 4L) |>
  ggml_layer_dense(3L,  activation = "softmax") |>
  ggml_compile(optimizer = "adam", loss = "categorical_crossentropy",
               backend = "cpu")
model <- ggml_fit(model, x, y, epochs = 30L, batch_size = 32L, verbose = 0L)

## -----------------------------------------------------------------------------
api <- ggml_plumber_api(model, max_rows = 1000L)

## ----eval=FALSE---------------------------------------------------------------
# plumber::pr_run(api, host = "127.0.0.1", port = 8000)
# # curl -X POST -H "Content-Type: application/json" \
# #      -d '{"x": [[5.1, 3.5, 1.4, 0.2]]}' http://127.0.0.1:8000/predict

## -----------------------------------------------------------------------------
v <- ggml_vetiver_model(model, "iris_mlp",
                        class_levels   = levels(iris$Species),
                        prototype_data = iris[0, 1:4])

board <- pins::board_temp()
vetiver::vetiver_pin_write(board, v)
v2 <- vetiver::vetiver_pin_read(board, "iris_mlp")
class(v2)

## -----------------------------------------------------------------------------
options(ggmlR.bundle_backend = "cpu")
restored <- bundle::unbundle(v2$model)
all.equal(ggml_predict(restored, x), ggml_predict(model, x))

