# Builders for synthetic PyTorch checkpoints, shared by test-pth.R and
# test-piece-transformer.R. A checkpoint is built byte by byte (a pickle of the
# shape torch.save() emits, plus one raw entry per storage) and zipped, so the
# tests need no fixture files and no Python.

pk_str    <- function(s) c(as.raw(0x8c), as.raw(nchar(s)), charToRaw(s))
pk_int    <- function(v) {
  if (v < 256) as.raw(c(0x4b, v))
  else c(as.raw(0x4d), writeBin(as.integer(v), raw(), size = 2L))
}
pk_global <- function(mod, name)
  c(as.raw(0x63), charToRaw(mod), as.raw(0x0a), charToRaw(name), as.raw(0x0a))
pk_tuple  <- function(...) c(as.raw(0x28), ..., as.raw(0x74))

# One tensor as torch emits it: _rebuild_tensor_v2(storage, offset, size,
# stride, requires_grad, hooks), the storage arriving as a persistent id.
pk_tensor <- function(storage, key, numel, offset = 0L, shape, stride = NULL) {
  if (is.null(stride)) stride <- rev(cumprod(rev(c(shape[-1L], 1L))))
  ints <- function(v) if (length(v)) do.call(pk_tuple, lapply(v, pk_int))
                      else as.raw(0x29)
  c(pk_global("torch._utils", "_rebuild_tensor_v2"),
    as.raw(0x28),
      pk_tuple(pk_str("storage"), pk_global("torch", storage), pk_str(key),
               pk_str("cpu"), pk_int(numel)),
      as.raw(0x51),
      pk_int(offset), ints(shape), ints(stride),
      as.raw(0x89), as.raw(0x29),
    as.raw(0x74), as.raw(0x52))
}

pk_dict <- function(items) {
  body <- unlist(lapply(names(items),
                        function(k) c(pk_str(k), items[[k]])), use.names = FALSE)
  c(as.raw(0x7d), as.raw(0x28), body, as.raw(0x75))
}

# pkl_body: pk_dict() bytes; storages: named list key -> raw bytes.
make_pth <- function(pkl_body, storages = list(), pkl_name = "data.pkl") {
  root <- file.path(tempfile("pth"), "archive")
  dir.create(file.path(root, "data"), recursive = TRUE)
  if (!is.null(pkl_name))
    writeBin(c(as.raw(c(0x80, 0x02)), pkl_body, as.raw(0x2e)),
             file.path(root, pkl_name))
  for (k in names(storages)) writeBin(storages[[k]], file.path(root, "data", k))
  zipfile <- paste0(dirname(root), ".pth")
  old <- setwd(dirname(root)); on.exit(setwd(old), add = TRUE)
  utils::zip(zipfile, "archive", flags = "-r9Xq")
  zipfile
}

f32 <- function(v) writeBin(as.numeric(v), raw(), size = 4L)

skip_if_no_zip <- function() skip_if(!nzchar(Sys.which("zip")), "no zip binary")
