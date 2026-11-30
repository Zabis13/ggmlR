# step_ggml_pca() (recipes) and po("ggml_pca") (mlr3pipelines): one PCA core,
# fitted on the training rows only, applied to new data by projection.

pca_backends <- function() {
  ok <- tryCatch(isTRUE(ggml_vulkan_available()) && ggml_vulkan_device_count() > 0,
                 error = function(e) FALSE)
  c("cpu", if (ok) "vulkan")
}

pca_data <- function(n = 80L) {
  set.seed(9L)
  z <- matrix(rnorm(n * 2), n, 2)
  x <- cbind(a = z[, 1], b = z[, 1] + 0.1 * z[, 2], c = z[, 2],
             d = rnorm(n, sd = 0.2), e = z[, 1] - z[, 2])
  as.data.frame(x)
}

for (backend in pca_backends()) {
  test_that(sprintf("[%s] core PCA matches prcomp up to sign, deterministic", backend), {
    d  <- pca_data()
    st <- ggmlR:::.ggmlr_pca_fit(d, num_comp = 3L, scale = TRUE, backend = backend)
    pr <- stats::prcomp(d, center = TRUE, scale. = TRUE, rank. = 3)
    # Vulkan f32 matmul runs at f16 precision for n > 8 (RX 9070): looser there
    tol <- if (backend == "cpu") 1e-4 else 5e-3
    expect_equal(st$stdev, unname(pr$sdev[1:3]), tolerance = tol)
    sc <- ggmlR:::.ggmlr_pca_project(st, d)
    expect_identical(dim(sc), c(nrow(d), 3L))
    expect_equal(abs(unname(sc)), abs(unname(pr$x[, 1:3])), tolerance = tol)
    # sign convention: the largest |loading| of each component is positive
    L <- st$loadings
    expect_true(all(vapply(seq_len(ncol(L)), function(j) L[which.max(abs(L[, j])), j] > 0,
                           logical(1))))
    st2 <- ggmlR:::.ggmlr_pca_fit(d, num_comp = 3L, scale = TRUE, backend = backend)
    expect_equal(ggmlR:::.ggmlr_pca_project(st2, d), sc)
  })
}

test_that("core PCA refuses missing values and constant columns when scaling", {
  d <- pca_data(); d$a[3] <- NA
  expect_error(ggmlR:::.ggmlr_pca_fit(d, 2L, backend = "cpu"), "missing values")
  d <- pca_data(); d$k <- 1
  expect_error(ggmlR:::.ggmlr_pca_fit(d, 2L, scale = TRUE, backend = "cpu"),
               "zero variance")
})

test_that("step_ggml_pca: prep on training rows only, bake projects new data", {
  skip_if_not_installed("recipes")
  d  <- pca_data()
  d$y <- d$a + rnorm(nrow(d))
  tr <- d[1:60, ]; te <- d[61:80, ]

  rec <- recipes::recipe(y ~ ., data = tr) |>
    step_ggml_pca(recipes::all_numeric_predictors(), num_comp = 2L,
                  scale = TRUE, backend = "cpu")
  pp <- recipes::prep(rec, training = tr)
  st <- pp$steps[[1]]$res
  expect_equal(unname(st$mean), unname(colMeans(tr[, 1:5])))   # training rows only

  b_tr <- recipes::bake(pp, new_data = NULL)
  expect_identical(names(b_tr), c("y", "PC1", "PC2"))
  b_te <- recipes::bake(pp, new_data = te)
  manual <- ggmlR:::.ggmlr_pca_project(st, te[, 1:5])
  expect_equal(unname(as.matrix(b_te[, c("PC1", "PC2")])), unname(manual))
  # the outcome is not needed in new data
  expect_identical(nrow(recipes::bake(pp, new_data = te[, 1:5])), nrow(te))

  # tidy: loadings in long form; untrained: the selectors
  td <- generics::tidy(pp, number = 1)
  expect_identical(nrow(td), 5L * 2L)
  expect_identical(sort(unique(td$component)), c("PC1", "PC2"))
  expect_true(all(is.na(generics::tidy(rec, number = 1)$value)))

  # keep_original_cols, prefix
  pk <- recipes::prep(recipes::recipe(y ~ ., data = tr) |>
    step_ggml_pca(recipes::all_numeric_predictors(), num_comp = 1L, prefix = "G",
                  keep_original_cols = TRUE, backend = "cpu"), training = tr)
  expect_true(all(c("a", "G1") %in% names(recipes::bake(pk, NULL))))

  # a prepped recipe survives saveRDS
  f <- tempfile(fileext = ".rds"); on.exit(unlink(f), add = TRUE)
  saveRDS(pp, f)
  expect_equal(recipes::bake(readRDS(f), new_data = te), b_te)

  # tunable num_comp
  tn <- generics::tunable(rec$steps[[1]])
  expect_identical(tn$name, "num_comp")
})

test_that("po('ggml_pca') trains on the task and predicts new rows like the step", {
  skip_if_not_installed("mlr3pipelines")
  skip_if_not_installed("mlr3")
  d <- pca_data()
  d$y <- d$a + rnorm(nrow(d))
  task <- mlr3::as_task_regr(d, target = "y")
  po <- mlr3pipelines::po("ggml_pca", num_comp = 2L, scale = TRUE, backend = "cpu")
  expect_s3_class(po, "PipeOpGGMLPCA")

  out <- po$train(list(task$clone()$filter(1:60)))[[1]]
  expect_setequal(out$feature_names, c("PC1", "PC2"))
  expect_equal(unname(po$state$mean), unname(colMeans(d[1:60, 1:5])))

  pred <- po$predict(list(task$clone()$filter(61:80)))[[1]]
  manual <- ggmlR:::.ggmlr_pca_project(po$state, d[61:80, 1:5])
  expect_equal(unname(as.matrix(pred$data(cols = c("PC1", "PC2")))), unname(manual))

  # in a graph learner, with the ggml learner after it
  gl <- mlr3::as_learner(
    mlr3pipelines::concat_graphs(mlr3pipelines::po("ggml_pca", num_comp = 2L, backend = "cpu"),
      mlr3::lrn("regr.ggml", epochs = 2L, backend = "cpu", seed = 1L)))
  gl$train(task, row_ids = 1:60)
  expect_length(gl$predict(task, row_ids = 61:80)$response, 20L)
})
