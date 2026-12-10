# pth_catalogue() / pth_load(): PyTorch checkpoints read without torch.
# The checkpoints are built by the helpers in helper-pth.R, so the tests need
# no fixture files and no Python.

test_that("pth_catalogue lists tensors without reading them", {
  skip_if_no_zip()
  f <- make_pth(
    pk_dict(list(
      w = pk_tensor("FloatStorage", "0", 6L, shape = c(2L, 3L)),
      b = pk_tensor("FloatStorage", "1", 3L, shape = 3L),
      s = pk_tensor("DoubleStorage", "2", 1L, shape = integer(0)))),
    list(`0` = f32(1:6), `1` = f32(1:3),
         `2` = writeBin(2.5, raw(), size = 8L)))
  on.exit(unlink(f), add = TRUE)

  cat <- pth_catalogue(f)
  expect_equal(cat$name, c("w", "b", "s"))
  expect_equal(cat$shape, c("2 x 3", "3", "scalar"))
  expect_equal(cat$dtype, c("f32", "f32", "f64"))
  expect_equal(cat$n, c(6, 3, 1))
  expect_equal(cat$bytes, c(24, 12, 8))
  expect_equal(cat$entry, c("archive/data/0", "archive/data/1", "archive/data/2"))
  expect_equal(attr(cat, "file"), normalizePath(f))
})

test_that("pth_load reverses dims and selects by name", {
  skip_if_no_zip()
  f <- make_pth(
    pk_dict(list(
      w = pk_tensor("FloatStorage", "0", 6L, shape = c(2L, 3L)),
      b = pk_tensor("FloatStorage", "1", 3L, shape = 3L),
      s = pk_tensor("DoubleStorage", "2", 1L, shape = integer(0)))),
    list(`0` = f32(1:6), `1` = f32(c(7, 8, 9)),
         `2` = writeBin(2.5, raw(), size = 8L)))
  on.exit(unlink(f), add = TRUE)

  w <- pth_load(f)
  expect_equal(names(w), c("w", "b", "s"))
  expect_equal(dim(w$w), c(3L, 2L))
  # row-major [2,3] bytes 1..6 read as a column-major 3x2 array
  expect_equal(w$w, array(as.numeric(1:6), c(3, 2)))
  expect_equal(w$b, c(7, 8, 9))
  expect_null(dim(w$b))
  expect_equal(w$s, 2.5)
  expect_equal(attr(w, "file"), normalizePath(f))

  only <- pth_load(f, names = "b")
  expect_equal(names(only), "b")
  expect_error(pth_load(f, names = c("b", "nope")), "no such tensor")
})

test_that("pth_load takes the tensor's own window of a shared storage", {
  skip_if_no_zip()
  f <- make_pth(
    pk_dict(list(
      a = pk_tensor("FloatStorage", "0", 5L, offset = 2L, shape = 2L),
      big = pk_tensor("FloatStorage", "0", 5L, offset = 4L, shape = 3L))),
    list(`0` = f32(1:5)))
  on.exit(unlink(f), add = TRUE)

  expect_equal(pth_load(f, names = "a")$a, c(3, 4))
  expect_error(pth_load(f, names = "big"), "runs past the end")
})

test_that("pth_load decodes every storage dtype", {
  skip_if_no_zip()
  specs <- list(
    f64  = list("DoubleStorage",   writeBin(c(1.5, -2), raw(), size = 8L), c(1.5, -2)),
    i64  = list("LongStorage",     writeBin(c(7L, -3L), raw(), size = 8L), c(7L, -3L)),
    i32  = list("IntStorage",      writeBin(c(7L, -3L), raw(), size = 4L), c(7L, -3L)),
    i16  = list("ShortStorage",    writeBin(c(7L, -3L), raw(), size = 2L), c(7L, -3L)),
    i8   = list("CharStorage",     writeBin(c(7L, -3L), raw(), size = 1L), c(7L, -3L)),
    u8   = list("ByteStorage",     as.raw(c(7, 250)), c(7L, 250L)),
    bool = list("BoolStorage",     as.raw(c(0, 1)), c(FALSE, TRUE)),
    f16  = list("HalfStorage",     as.raw(c(0x00, 0x3c, 0x00, 0xc0)), c(1, -2)),
    bf16 = list("BFloat16Storage", as.raw(c(0x80, 0x3f, 0x00, 0xc0)), c(1, -2)))

  items <- lapply(seq_along(specs), function(i)
    pk_tensor(specs[[i]][[1L]], as.character(i - 1L), 2L, shape = 2L))
  names(items) <- names(specs)
  stor <- lapply(specs, `[[`, 2L)
  names(stor) <- as.character(seq_along(specs) - 1L)

  f <- make_pth(pk_dict(items), stor)
  on.exit(unlink(f), add = TRUE)

  got <- pth_load(f)
  for (nm in names(specs)) expect_equal(got[[nm]], specs[[nm]][[3L]], info = nm)
  expect_equal(pth_catalogue(f)$dtype, names(specs))
})

test_that(".pth_half handles subnormals and the infinities", {
  # 0x0001 = smallest subnormal, 0x7c00 = +Inf, 0xfc00 = -Inf, 0x7e00 = NaN
  v <- ggmlR:::.pth_half(as.raw(c(0x01, 0x00, 0x00, 0x7c, 0x00, 0xfc, 0x00, 0x7e)))
  expect_equal(v[1L], 2^-14 / 1024)
  expect_equal(v[2:3], c(Inf, -Inf))
  expect_true(is.nan(v[4L]))
})

test_that("a wrapped state_dict is unwrapped", {
  skip_if_no_zip()
  inner <- pk_dict(list(w = pk_tensor("FloatStorage", "0", 2L, shape = 2L)))
  f <- make_pth(pk_dict(list(epoch = pk_int(3L), model_state_dict = inner)),
                list(`0` = f32(c(4, 5))))
  on.exit(unlink(f), add = TRUE)
  expect_equal(pth_catalogue(f)$name, "w")
  expect_equal(pth_load(f)$w, c(4, 5))
})

test_that("pth readers fail clearly on bad checkpoints", {
  skip_if_no_zip()
  no_pkl <- make_pth(NULL, list(`0` = f32(1)), pkl_name = NULL)
  expect_error(pth_catalogue(no_pkl), "no data.pkl")

  none <- make_pth(pk_dict(list(epoch = pk_int(3L))))
  expect_error(pth_catalogue(none), "no tensors found")

  bad <- make_pth(pk_dict(list(
    w = pk_tensor("ComplexStorage", "0", 2L, shape = 2L))), list(`0` = f32(1:2)))
  expect_error(pth_catalogue(bad), "unsupported storage ComplexStorage")

  expect_error(pth_catalogue(file.path(tempdir(), "missing.pth")))
  expect_error(ggmlR:::.pth_read_storage(no_pkl, "archive/data/0", "c128", 1L),
               "cannot read dtype")
})

test_that(".pth_unpickle covers the scalar, tuple, memo and list opcodes", {
  up <- function(...) ggmlR:::.pth_unpickle(as.raw(c(...)))
  expect_equal(up(0x80, 2, 0x4a, 0xfb, 0xff, 0xff, 0xff, 0x2e), -5L)
  expect_equal(up(0x4d, 0x00, 0x01, 0x2e), 256L)
  expect_equal(up(0x8a, 2, 0x00, 0x01, 0x2e), 256)
  expect_equal(up(0x8a, 1, 0xff, 0x2e), -1)
  expect_equal(up(0x8a, 0, 0x2e), 0)
  expect_equal(up(0x58, 3, 0, 0, 0, 0x61, 0x62, 0x63, 0x2e), "abc")
  expect_true(up(0x88, 0x2e))
  expect_false(up(0x89, 0x2e))
  expect_equal(up(0x4b, 1, 0x85, 0x2e), list(1L))
  expect_equal(up(0x4b, 1, 0x4b, 2, 0x86, 0x2e), list(1L, 2L))
  expect_equal(up(0x4b, 1, 0x4b, 2, 0x4b, 3, 0x87, 0x2e), list(1L, 2L, 3L))
  expect_equal(up(0x4b, 7, 0x71, 0x00, 0x68, 0x00, 0x86, 0x2e), list(7L, 7L))
  expect_equal(up(0x4b, 7, 0x72, 1, 0, 0, 0, 0x6a, 1, 0, 0, 0, 0x86, 0x2e),
               list(7L, 7L))
  expect_equal(up(0x5d, 0x28, 0x4b, 1, 0x4b, 2, 0x65, 0x2e), list(1L, 2L))
  expect_equal(up(0x7d, 0x28, 0x8c, 1, 0x6b, 0x4b, 9, 0x75, 0x2e), list(k = 9L))
  expect_equal(up(0x7d, 0x8c, 1, 0x6b, 0x4b, 9, 0x73, 0x2e), list(k = 9L))
  g <- up(0x8c, 3, 0x61, 0x2e, 0x62, 0x8c, 1, 0x63, 0x93, 0x2e)
  expect_equal(g$name, "c")
  expect_error(up(0xff), "unsupported pickle opcode 0xff")
})
