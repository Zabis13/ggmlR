# ggml_inject.Seurat: the graph / coldata / transform / reduction branches.
# (The plain reduction path is also covered in test-sc-seurat.R.)

inject_fixture <- function(v3 = FALSE, seed = 5L) {
  skip_if_not_installed("SeuratObject")
  skip_if_not_installed("Matrix")
  if (v3) {
    old <- options(Seurat.object.assay.version = "v3")
    on.exit(options(old))
  }
  set.seed(seed)
  counts <- matrix(rpois(20 * 30, lambda = 4), nrow = 20,
                   dimnames = list(paste0("G", 1:20), paste0("C", 1:30)))
  so <- SeuratObject::CreateSeuratObject(
    counts = methods::as(counts, "dgCMatrix"))
  if (v3) skip_if_not(inherits(so[["RNA"]], "Assay"), "no legacy v4 Assay")
  so
}

test_that("a graph result lands in <assay>_nn and <assay>_snn", {
  so <- inject_fixture()
  n <- 30L
  nn  <- Matrix::sparseMatrix(i = c(1, 2, 3), j = c(2, 3, 1), x = 1,
                              dims = c(n, n),
                              dimnames = list(colnames(so), colnames(so)))
  snn <- nn * 0.5
  res <- ggml_result(matrix(0, n, 1),
                     metadata = list(kind = "graph", nn = nn, snn = snn,
                                     backend = "cpu", k = 3L),
                     timings = c(total = 0.1))
  out <- ggml_inject(so, res, reduction_name = "nbrs")

  expect_true(all(c("RNA_nn", "RNA_snn") %in% names(out@graphs)))
  expect_s4_class(out[["RNA_snn"]], "Graph")
  expect_equal(sum(out[["RNA_nn"]]), 3)
  expect_equal(sum(out[["RNA_snn"]]), 1.5)

  misc <- SeuratObject::Misc(out, "nbrs_ggml")
  expect_equal(misc$backend, "cpu")
  expect_equal(misc$k, 3L)
  expect_null(misc$nn)                 # bulky payloads are not duplicated
  expect_null(misc$snn)

  # a custom assay name is honoured
  out2 <- ggml_inject(so, res, assay = "RNA")
  expect_true("RNA_snn" %in% names(out2@graphs))
})

test_that("a coldata result is added to meta.data", {
  so <- inject_fixture()
  emb <- matrix(seq_len(30) / 10, 30, 1,
                dimnames = list(colnames(so), "largest_gene_pct"))
  res <- ggml_result(emb, metadata = list(kind = "coldata", backend = "cpu"),
                     timings = c(total = 0.1))
  out <- ggml_inject(so, res)

  expect_true("largest_gene_pct" %in% colnames(out[[]]))
  expect_equal(unname(out$largest_gene_pct), as.numeric(emb))
  expect_equal(SeuratObject::Misc(out, "ggml_ggml")$backend, "cpu")
})

test_that("a transform result overwrites an assay layer (v5)", {
  so <- inject_fixture()
  mat <- matrix(1:600 / 10, 20, 30, dimnames = list(rownames(so), colnames(so)))
  res <- ggml_result(mat, metadata = list(kind = "transform", layer = "data",
                                          backend = "cpu"),
                     timings = c(total = 0.1))
  out <- ggml_inject(so, res)
  expect_equal(as.matrix(SeuratObject::LayerData(out, layer = "data")), mat,
               ignore_attr = TRUE)
  expect_equal(SeuratObject::Misc(out, "data_ggml")$backend, "cpu")

  # layer defaults to "data" when the metadata omits it
  res2 <- ggml_result(mat * 2, metadata = list(kind = "transform"))
  out2 <- ggml_inject(so, res2)
  expect_equal(as.matrix(SeuratObject::LayerData(out2, layer = "data")),
               mat * 2, ignore_attr = TRUE)
})

test_that("a transform result overwrites an assay layer (legacy v4)", {
  so <- inject_fixture(v3 = TRUE)
  mat <- matrix(1:600 / 10, 20, 30, dimnames = list(rownames(so), colnames(so)))
  res <- ggml_result(mat, metadata = list(kind = "transform", layer = "data"))
  out <- ggml_inject(so, res)
  expect_equal(as.matrix(SeuratObject::GetAssayData(out, layer = "data")), mat,
               ignore_attr = TRUE)
})

test_that("a reduction keeps stdev and loadings and drops them from Misc", {
  so <- inject_fixture()
  emb <- matrix(rnorm(30 * 3), 30, 3, dimnames = list(colnames(so), NULL))
  load <- matrix(rnorm(20 * 3), 20, 3, dimnames = list(rownames(so), NULL))
  res <- ggml_result(emb, metadata = list(stdev = c(3, 2, 1), loadings = load,
                                          backend = "cpu", a = 1.5),
                     timings = c(total = 0.1))
  out <- ggml_inject(so, res, reduction_name = "red", key = "RED_")

  expect_equal(SeuratObject::Stdev(out, "red"), c(3, 2, 1))
  expect_equal(colnames(SeuratObject::Embeddings(out, "red")),
               paste0("RED_", 1:3))
  expect_equal(dim(SeuratObject::Loadings(out, "red")), c(20L, 3L))
  misc <- SeuratObject::Misc(out, "red_ggml")
  expect_equal(misc$a, 1.5)
  expect_null(misc$loadings)
  expect_null(misc$stdev)

  expect_error(ggml_inject(so, list(embedding = emb)), "must be a ggml_result")
})
