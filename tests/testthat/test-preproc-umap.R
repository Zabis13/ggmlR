# step_ggml_umap() (recipes) and po("ggml_umap") (mlr3pipelines): UMAP fitted
# on the training rows, new rows placed uwot-style (training points fixed).

umap_backends <- function() {
  ok <- tryCatch(isTRUE(ggml_vulkan_available()) && ggml_vulkan_device_count() > 0,
                 error = function(e) FALSE)
  c("cpu", if (ok) "vulkan")
}

# three well separated blobs in 5-D
umap_blobs <- function(n_per = 60L, seed = 5L) {
  set.seed(seed)
  centers <- rbind(rep(0, 5), rep(6, 5), c(6, -6, 0, 6, -6))
  lab <- rep(1:3, each = n_per)
  x <- centers[lab, ] + matrix(rnorm(length(lab) * 5), ncol = 5)
  colnames(x) <- paste0("v", 1:5)
  list(x = x, lab = lab)
}

# label of each query point = majority label of its k nearest reference points
umap_knn_label <- function(Yq, Yr, lab_r, k = 5L) {
  apply(Yq, 1L, function(q) {
    d <- colSums((t(Yr) - q)^2)
    as.integer(names(which.max(table(lab_r[order(d)[seq_len(k)]]))))
  })
}

test_that("CPU cross distances and chunked kNN of new points", {
  set.seed(1L)
  Q <- matrix(rnorm(30 * 4), 30, 4); R <- matrix(rnorm(50 * 4), 50, 4)
  ref <- as.matrix(stats::dist(rbind(Q, R)))[1:30, 31:80]^2
  expect_equal(unname(ggmlR:::.ggmlr_cross_sqdist(Q, R)), unname(ref), tolerance = 1e-8)
  kn <- ggmlR:::.ggmlr_umap_knnx(Q, R, 5L, backend = "cpu", chunk_cells = 500)
  expect_identical(kn$backend, "cpu")
  expect_identical(kn$idx, unname(t(apply(ref, 1L, function(d) order(d)[1:5]))))
  expect_equal(kn$dist, unname(sqrt(t(apply(ref, 1L, function(d) sort(d)[1:5])))))
})

test_that("GPU query-mode kNN (knn_tiled.comp) matches the CPU, falls back past limits", {
  skip_if(!("vulkan" %in% umap_backends()), "no Vulkan device")
  set.seed(2L)
  Q <- matrix(rnorm(300 * 12), 300, 12); R <- matrix(rnorm(2000 * 12), 2000, 12)
  cpu <- ggmlR:::.ggmlr_umap_knnx(Q, R, 15L, backend = "cpu")
  gpu <- ggmlR:::.ggmlr_umap_knnx(Q, R, 15L, backend = "vulkan")
  expect_identical(gpu$backend, "vulkan")
  # exact kNN in f32: same neighbour sets; distances to f32 precision
  expect_identical(t(apply(gpu$idx, 1L, sort)), t(apply(cpu$idx, 1L, sort)))
  expect_equal(gpu$dist, cpu$dist, tolerance = 1e-5)

  # beyond the kernel's limits (k > 32, dims > 64): the CPU path answers
  expect_identical(ggmlR:::.ggmlr_umap_knnx(Q, R, 40L, backend = "vulkan")$backend, "cpu")
  Qw <- matrix(rnorm(20 * 70), 20, 70); Rw <- matrix(rnorm(100 * 70), 100, 70)
  expect_identical(ggmlR:::.ggmlr_umap_knnx(Qw, Rw, 5L, backend = "vulkan")$backend, "cpu")

  # self mode of the same kernel is unchanged (UMAP fit path)
  s_gpu <- ggmlR:::.ggmlr_knn_gpu(R, 10L)
  skip_if(is.null(s_gpu), "self-mode GPU kNN declined")
  D <- as.matrix(stats::dist(R)); diag(D) <- Inf
  s_ref <- unname(t(apply(D, 1L, function(d) sort(order(d)[1:10]))))
  expect_identical(unname(t(apply(s_gpu$idx, 1L, sort))), s_ref)
})

test_that("fit in any dimension; the C SGD handles dim != 2", {
  b <- umap_blobs(30L)
  for (nc in c(1L, 2L, 3L)) {
    st <- ggmlR:::.ggmlr_umap_fit(b$x, list(num_comp = nc, epochs = 50L,
                                            backend = "cpu"))
    expect_identical(dim(st$embedding), c(nrow(b$x), nc))
    expect_true(all(is.finite(st$embedding)))
  }
})

test_that("transform: training rows land near their fit, new rows in their blob", {
  b  <- umap_blobs(60L)
  tr <- seq_len(nrow(b$x)) %% 4L != 0L                       # 3/4 train, 1/4 new
  st <- ggmlR:::.ggmlr_umap_fit(b$x[tr, ], list(epochs = 150L, backend = "cpu",
                                                seed = 7L))
  Yfit <- st$embedding

  # training rows placed again: close to their fitted positions
  Ytr <- ggmlR:::.ggmlr_umap_transform(st, b$x[tr, ])
  expect_identical(colnames(Ytr), c("UMAP1", "UMAP2"))
  spread <- mean(apply(Yfit, 2L, stats::sd))
  expect_lt(stats::median(sqrt(rowSums((Ytr - Yfit)^2))), 0.25 * spread)
  # and their neighbourhoods are kept: share of common 10 nearest neighbours
  nn <- function(Y, i, k = 10L) order(colSums((t(Y) - Y[i, ])^2))[2:(k + 1L)]
  shared <- mean(vapply(seq_len(nrow(Yfit)), function(i)
    length(intersect(nn(Yfit, i), nn(Ytr, i))) / 10, numeric(1)))
  expect_gt(shared, 0.5)

  # new rows land among the training rows of their own blob
  Ynew <- ggmlR:::.ggmlr_umap_transform(st, b$x[!tr, ])
  pred <- umap_knn_label(Ynew, Yfit, b$lab[tr])
  expect_gt(mean(pred == b$lab[!tr]), 0.95)

  # deterministic, and the session RNG is left alone
  set.seed(99L); r1 <- runif(1)
  set.seed(99L)
  Ynew2 <- ggmlR:::.ggmlr_umap_transform(st, b$x[!tr, ])
  expect_identical(runif(1), r1)
  expect_identical(Ynew2, Ynew)
})

test_that("step_ggml_umap: prep on training rows, bake new rows, saveRDS", {
  skip_if_not_installed("recipes")
  b  <- umap_blobs(40L)
  d  <- data.frame(b$x, y = factor(b$lab))
  tr <- d[seq_len(nrow(d)) %% 4L != 0L, ]; te <- d[seq_len(nrow(d)) %% 4L == 0L, ]
  rec <- recipes::recipe(y ~ ., data = tr) |>
    step_ggml_umap(recipes::all_numeric_predictors(), num_comp = 3L, epochs = 80L,
                   backend = "cpu", seed = 11L)
  pp <- recipes::prep(rec, training = tr)
  expect_identical(nrow(pp$steps[[1]]$res$x), nrow(tr))           # train rows only
  b_te <- recipes::bake(pp, new_data = te[paste0("v", 1:5)])
  expect_identical(names(b_te), paste0("UMAP", 1:3))
  expect_identical(nrow(b_te), nrow(te))

  f <- tempfile(fileext = ".rds"); on.exit(unlink(f), add = TRUE)
  saveRDS(pp, f)
  expect_equal(recipes::bake(readRDS(f), new_data = te), recipes::bake(pp, new_data = te))
  expect_setequal(generics::tunable(rec$steps[[1]])$name,
                  c("num_comp", "neighbors", "min_dist"))
})

test_that("po('ggml_umap'): fitted embedding for training, transform for new rows", {
  skip_if_not_installed("mlr3pipelines")
  skip_if_not_installed("mlr3")
  b <- umap_blobs(40L)
  d <- data.frame(b$x, y = factor(b$lab))
  task <- mlr3::as_task_classif(d, target = "y")
  po <- mlr3pipelines::po("ggml_umap", epochs = 80L, backend = "cpu")
  expect_s3_class(po, "PipeOpGGMLUMAP")
  out <- po$train(list(task$clone()$filter(1:90)))[[1]]
  expect_setequal(out$feature_names, c("UMAP1", "UMAP2"))
  expect_equal(unname(as.matrix(out$data(cols = c("UMAP1", "UMAP2")))),
               unname(po$state$embedding))
  pred <- po$predict(list(task$clone()$filter(91:120)))[[1]]
  expect_identical(pred$nrow, 30L)
})
