# In-memory model serialization: ggml_serialize_model() / ggml_unserialize_model().
#
# A model holds external pointers (tensors, backend buffers), so base
# serialize() cannot carry it. The payload is the same pure-R list
# ggml_save_model() writes (nn_model_payload()), wrapped in an envelope:
#
#   offset  size  field
#   0       8     magic "GGMLRMDL"
#   8       4     schema version (int32)           -- envelope layout
#   12      4     codec (int32): 1 = safe, 2 = R serialize() (trusted only)
#   16      4     model format (int32)             -- NN_MODEL_FORMAT
#   20      4     length L of the ggmlR version string (int32, <= 64)
#   24      L     ggmlR version that wrote it (UTF-8)
#   24+L    8     payload length in bytes (double, whole number)
#   32+L    4     CRC-32 of the payload (uint32)
#   36+L    ...   payload
#
# Everything little-endian, whatever the platform.
#
# The safe codec (codec 1) knows a fixed set of values: NULL, logical,
# integer, double and character vectors, and lists; attributes only `names`,
# `dim` and `class`. Decoding builds plain data and never evaluates anything;
# every length is checked against the bytes left before anything is
# allocated, and list nesting is bounded. Functions, environments, symbols,
# external pointers and every other type are refused when encoding.
#
# Codec 2 is R's serialize(): it is what a model with custom layers (R
# functions) needs, and unserializing it can run code. It is written only on
# request (allow_code = TRUE) and read only on request (trusted = TRUE), by a
# separate code path.

NN_SER_MAGIC    <- charToRaw("GGMLRMDL")
NN_SER_SCHEMA   <- 1L
NN_SER_CODEC_SAFE    <- 1L
NN_SER_CODEC_TRUSTED <- 2L
NN_SER_MAX_DEPTH <- 100L
NN_SER_ATTRS     <- c("names", "dim", "class")

# ---------------------------------------------------------------------------
# Safe codec: encode
# ---------------------------------------------------------------------------

nn_ser_int  <- function(v) writeBin(as.integer(v), raw(), size = 4L, endian = "little")
nn_ser_dbl  <- function(v) writeBin(as.double(v),  raw(), size = 8L, endian = "little")
nn_ser_str1 <- function(s) {
  # one string: int32 byte length (-1 = NA), then the UTF-8 bytes
  if (is.na(s)) return(nn_ser_int(-1L))
  b <- charToRaw(enc2utf8(s))
  c(nn_ser_int(length(b)), b)
}

nn_codec_encode <- function(x) {
  out <- vector("list", 64L)
  n <- 0L
  put <- function(r) {
    if (n == length(out)) length(out) <<- 2L * length(out)
    n <<- n + 1L
    out[[n]] <<- r
  }
  enc <- function(v, path, depth) {
    if (depth > NN_SER_MAX_DEPTH)
      stop(sprintf("ggml_serialize_model(): nesting deeper than %d at %s",
                   NN_SER_MAX_DEPTH, path), call. = FALSE)
    if (is.null(v)) { put(as.raw(0L)); return(invisible()) }
    tag <- switch(typeof(v), logical = 1L, integer = 2L, double = 3L,
                  character = 4L, list = 5L, NA_integer_)
    if (is.na(tag))
      stop(sprintf(paste0("ggml_serialize_model(): %s is of type '%s', which ",
                          "the safe format does not carry"), path, typeof(v)),
           call. = FALSE)
    put(as.raw(tag))
    # attributes: a fixed set, in a fixed order
    a <- attributes(v)
    bad <- setdiff(names(a), NN_SER_ATTRS)
    if (length(bad))
      stop(sprintf("ggml_serialize_model(): %s has attribute(s) %s, which the ",
                   path, paste0("'", bad, "'", collapse = ", ")),
           "safe format does not carry", call. = FALSE)
    keep <- intersect(NN_SER_ATTRS, names(a))
    put(nn_ser_int(length(keep)))
    for (k in keep) {
      val <- a[[k]]
      if (k == "names") nn_ser_check_names(val, path)
      if (k == "dim" && !is.integer(val)) val <- as.integer(val)
      put(nn_ser_str1(k))
      enc(val, sprintf("%s@%s", path, k), depth + 1L)
    }
    len <- length(v)
    put(nn_ser_dbl(len))
    switch(tag,
      put(nn_ser_int(as.integer(v))),                    # logical: 0/1/NA
      put(nn_ser_int(v)),                                # integer
      put(nn_ser_dbl(v)),                                # double
      { if (!all(is.na(v) | validUTF8(enc2utf8(v))))
          stop(sprintf("ggml_serialize_model(): %s holds a string that is not ",
                       path), "valid UTF-8", call. = FALSE)
        for (s in v) put(nn_ser_str1(s)) },
      { nms <- names(v)
        for (i in seq_len(len)) {
          el <- if (is.null(nms)) sprintf("%s[[%d]]", path, i)
                else sprintf("%s$%s", path, nms[i])
          enc(v[[i]], el, depth + 1L)
        } })
    invisible()
  }
  enc(x, "model", 0L)
  do.call(c, out[seq_len(n)])
}

# Names must be UTF-8, non-empty and unique: a list keyed by names cannot
# round-trip otherwise.
nn_ser_check_names <- function(nms, path) {
  if (!is.character(nms))
    stop(sprintf("ggml_serialize_model(): %s has non-character names", path),
         call. = FALSE)
  if (anyNA(nms) || any(!nzchar(nms)))
    stop(sprintf("ggml_serialize_model(): %s has empty or NA names", path),
         call. = FALSE)
  if (anyDuplicated(nms))
    stop(sprintf("ggml_serialize_model(): %s has duplicated name '%s'", path,
                 nms[anyDuplicated(nms)]), call. = FALSE)
  if (!all(validUTF8(enc2utf8(nms))))
    stop(sprintf("ggml_serialize_model(): %s has names that are not UTF-8", path),
         call. = FALSE)
  invisible()
}

# ---------------------------------------------------------------------------
# Safe codec: decode
# ---------------------------------------------------------------------------

nn_codec_decode <- function(buf) {
  if (!is.raw(buf)) stop("nn_codec_decode: expected a raw vector", call. = FALSE)
  total <- length(buf)
  pos <- 0L                                          # bytes consumed
  fail <- function(msg) stop("ggml_unserialize_model(): corrupt payload: ", msg,
                             call. = FALSE)
  take <- function(nbytes) {
    if (nbytes < 0 || nbytes > total - pos)
      fail(sprintf("needs %.0f more byte(s) at offset %d, %d left",
                   nbytes, pos, total - pos))
    r <- buf[pos + seq_len(nbytes)]
    pos <<- pos + as.integer(nbytes)
    r
  }
  rd_int <- function(k = 1L) readBin(take(4L * k), "integer", n = k, size = 4L,
                                     endian = "little")
  rd_dbl <- function(k = 1L) readBin(take(8L * k), "double", n = k, size = 8L,
                                     endian = "little")
  rd_len <- function(elsize) {
    len <- rd_dbl()
    if (!is.finite(len) || len < 0 || len != floor(len))
      fail(sprintf("invalid length %s at offset %d", format(len), pos - 8L))
    # Check before allocating: every element needs at least `elsize` bytes.
    if (len * elsize > total - pos)
      fail(sprintf("length %.0f needs at least %.0f byte(s), %d left",
                   len, len * elsize, total - pos))
    len
  }
  rd_str <- function() {
    nb <- rd_int()
    if (nb == -1L) return(NA_character_)
    if (is.na(nb) || nb < 0L) fail(sprintf("invalid string length at offset %d", pos - 4L))
    s <- rawToChar(take(nb))
    if (!validUTF8(s)) fail(sprintf("string before offset %d is not valid UTF-8", pos))
    Encoding(s) <- "UTF-8"
    s
  }
  dec <- function(depth) {
    if (depth > NN_SER_MAX_DEPTH)
      fail(sprintf("nesting deeper than %d", NN_SER_MAX_DEPTH))
    tag <- as.integer(take(1L))
    if (tag == 0L) return(NULL)
    if (tag < 1L || tag > 5L) fail(sprintf("unknown type tag %d at offset %d", tag, pos - 1L))
    n_attr <- rd_int()
    if (is.na(n_attr) || n_attr < 0L || n_attr > length(NN_SER_ATTRS))
      fail(sprintf("invalid attribute count at offset %d", pos - 4L))
    attrs <- list()
    for (i in seq_len(n_attr)) {
      k <- rd_str()
      if (is.na(k) || !k %in% NN_SER_ATTRS || k %in% names(attrs))
        fail(sprintf("attribute '%s' not allowed", k))
      val <- dec(depth + 1L)
      if (k %in% c("names", "class") && !is.character(val))
        fail(sprintf("attribute '%s' must be character", k))
      if (k == "dim" && (!is.integer(val) || anyNA(val) || any(val < 0L)))
        fail("attribute 'dim' must be non-negative integers")
      attrs[[k]] <- val
    }
    v <- switch(tag,
      { len <- rd_len(4)
        iv <- rd_int(len)
        if (any(!is.na(iv) & iv != 0L & iv != 1L)) fail("logical value not 0/1/NA")
        as.logical(iv) },
      { len <- rd_len(4); rd_int(len) },
      { len <- rd_len(8); rd_dbl(len) },
      { len <- rd_len(4); vapply(seq_len(len), function(i) rd_str(), character(1)) },
      { len <- rd_len(1)
        l <- vector("list", len)
        for (i in seq_len(len)) {
          el <- dec(depth + 1L)
          if (!is.null(el)) l[[i]] <- el
        }
        l })
    if (!is.null(attrs$names)) {
      nms <- attrs$names
      if (length(nms) != length(v)) fail("names do not match the length")
      if (anyNA(nms) || any(!nzchar(nms)) || anyDuplicated(nms))
        fail("empty, NA or duplicated names")
      names(v) <- nms
    }
    if (!is.null(attrs$dim)) {
      if (prod(attrs$dim) != length(v)) fail("dim does not match the length")
      dim(v) <- attrs$dim
    }
    if (!is.null(attrs$class)) class(v) <- attrs$class
    v
  }
  v <- dec(0L)
  if (pos != total) fail(sprintf("%d trailing byte(s)", total - pos))
  v
}

# ---------------------------------------------------------------------------
# Envelope
# ---------------------------------------------------------------------------

# Layers whose config holds an R function, as "layer 'name'" labels.
nn_ser_code_layers <- function(payload) {
  has_fn <- function(x) {
    if (is.function(x) || is.environment(x)) return(TRUE)
    if (is.list(x)) for (el in x) if (has_fn(el)) return(TRUE)
    FALSE
  }
  hits <- character(0)
  if (identical(payload$model_class, "ggml_sequential_model")) {
    for (i in seq_along(payload$layers)) {
      l <- payload$layers[[i]]
      if (has_fn(l$config))
        hits <- c(hits, sprintf("layer %d '%s' (%s)", i, l$name %||% "", l$type))
    }
  } else {
    seen <- character(0)
    walk <- function(node) {
      if (!is.list(node) || is.null(node$id) || node$id %in% seen) return()
      seen <<- c(seen, node$id)
      if (has_fn(node$config))
        hits <<- c(hits, sprintf("node '%s' (%s)", node$config$name %||% node$id,
                                 node$node_type %||% "?"))
      for (p in node$parents) walk(p)
    }
    for (o in payload$outputs) walk(o)
  }
  hits
}

#' Serialize a Model to a Raw Vector
#'
#' \code{ggml_serialize_model()} turns a compiled model -- architecture,
#' trained weights and compilation settings -- into a raw vector;
#' \code{ggml_unserialize_model()} restores it. This is
#' \code{\link{ggml_save_model}} / \code{\link{ggml_load_model}} without a
#' file: for storing a model in a database or a pins board, sending it to
#' another process, or wrapping it with \pkg{bundle}.
#'
#' @section Safe by default:
#' Reading a model never runs code unless asked to. The default format
#' carries only data -- logical, integer, double and character vectors, lists,
#' and the attributes \code{names}, \code{dim} and \code{class} -- and the
#' reader builds plain values from it, checking every length against the bytes
#' that are actually there before allocating, and bounding the nesting depth.
#' A damaged or crafted input gives an R error, not a crash.
#'
#' A model with custom layers (\code{\link{ggml_layer_custom}}) holds R
#' functions, which are code. The safe format refuses them, naming the
#' layers. \code{allow_code = TRUE} stores such a model with R's
#' \code{serialize()} instead, and reading it back then requires
#' \code{trusted = TRUE}: that path \strong{runs code from the input} and is
#' only for models you wrote yourself.
#'
#' @section Integrity:
#' The envelope carries a magic tag, the schema version, the model format, the
#' ggmlR version that wrote it, the payload length and a CRC-32 of the
#' payload. These are checked before the payload is decoded, so a truncated or
#' damaged input, or one written by a newer ggmlR, is reported as such. The
#' CRC detects accidental corruption only -- anyone can recompute it -- so it is
#' not a check of authenticity; protecting against tampering needs a signature
#' or HMAC on top.
#'
#' The bytes are the same on every platform (little-endian). No backend is
#' stored: a model trained on the GPU loads on the CPU and vice versa, and a
#' quantized model is quantized again from its f32 weights on load.
#'
#' @param model A compiled \code{ggml_sequential_model} or
#'   \code{ggml_functional_model}.
#' @param allow_code Logical. \code{FALSE} (default) refuses models that hold
#'   R functions; \code{TRUE} stores them with \code{serialize()} (see Safe by
#'   default).
#' @return \code{ggml_serialize_model()}: a raw vector.
#' @seealso \code{\link{ggml_save_model}}
#' @export
#' @examples
#' \donttest{
#' model <- ggml_model_sequential() |>
#'   ggml_layer_dense(8L, activation = "relu", input_shape = 4L) |>
#'   ggml_layer_dense(1L)
#' model <- ggml_compile(model, optimizer = "adam", loss = "mse",
#'                       backend = "cpu")
#' x <- matrix(runif(64 * 4), 64, 4)
#' model <- ggml_fit(model, x, matrix(rowSums(x)), epochs = 1L,
#'                   batch_size = 32L, verbose = 0L)
#' bytes <- ggml_serialize_model(model)
#' model2 <- ggml_unserialize_model(bytes, backend = "cpu")
#' all.equal(ggml_predict(model2, x), ggml_predict(model, x))
#' }
ggml_serialize_model <- function(model, allow_code = FALSE) {
  if (!inherits(model, c("ggml_sequential_model", "ggml_functional_model")))
    stop("ggml_serialize_model() needs a ggml sequential or functional model",
         call. = FALSE)
  if (!is.logical(allow_code) || length(allow_code) != 1L || is.na(allow_code))
    stop("'allow_code' must be TRUE or FALSE", call. = FALSE)
  nn_ser_pack(nn_model_payload(model), allow_code, "ggml_serialize_model()")
}

# A model payload (nn_model_payload(), possibly with extra fields such as a
# checkpoint's) -> the envelope bytes.
nn_ser_pack <- function(payload, allow_code, what) {
  code <- nn_ser_code_layers(payload)
  if (length(code) && !allow_code)
    stop(what, ": ", paste(code, collapse = ", "),
         " hold(s) an R function (a custom layer's forward/init). The safe ",
         "format carries data only, and an R function is code. Use ",
         "allow_code = TRUE to store it anyway; reading it back then needs ",
         "ggml_unserialize_model(trusted = TRUE), which runs code from the ",
         "input.", call. = FALSE)
  codec <- if (length(code)) NN_SER_CODEC_TRUSTED else NN_SER_CODEC_SAFE
  body <- if (codec == NN_SER_CODEC_SAFE) nn_codec_encode(payload)
          else serialize(payload, connection = NULL, xdr = TRUE)
  ver <- charToRaw(enc2utf8(as.character(utils::packageVersion("ggmlR"))))
  c(NN_SER_MAGIC,
    nn_ser_int(NN_SER_SCHEMA),
    nn_ser_int(codec),
    nn_ser_int(NN_MODEL_FORMAT),
    nn_ser_int(length(ver)), ver,
    nn_ser_dbl(length(body)),
    writeBin(nn_ser_crc_to_int(.Call("R_ggml_crc32", body, PACKAGE = "ggmlR")),
             raw(), size = 4L, endian = "little"),
    body)
}

# CRC as an unsigned 32-bit number (double) <-> the int32 bit pattern stored.
nn_ser_crc_to_int <- function(crc) as.integer(if (crc >= 2^31) crc - 2^32 else crc)
nn_ser_int_to_crc <- function(i)   if (i < 0L) i + 2^32 else as.double(i)

#' @rdname ggml_serialize_model
#' @param x A raw vector from \code{ggml_serialize_model()}.
#' @param backend Backend for the restored model: \code{"auto"}, \code{"cpu"}
#'   or \code{"vulkan"}.
#' @param trusted Logical. \code{FALSE} (default) reads the safe format only.
#'   \code{TRUE} also reads a model stored with \code{allow_code = TRUE}, which
#'   \strong{runs code from \code{x}}: only for your own data.
#' @return \code{ggml_unserialize_model()}: a compiled model.
#' @export
ggml_unserialize_model <- function(x, backend = "auto", trusted = FALSE) {
  if (!is.logical(trusted) || length(trusted) != 1L || is.na(trusted))
    stop("'trusted' must be TRUE or FALSE", call. = FALSE)
  nn_model_from_payload(nn_ser_payload(x, trusted), backend,
                        label = "the serialized model")
}

# Envelope bytes -> the checked model payload (with any extra fields, such as
# a checkpoint's), without building the model.
nn_ser_payload <- function(x, trusted) {
  env <- nn_ser_open(x)
  payload <- if (env$codec == NN_SER_CODEC_SAFE) {
    nn_codec_decode(env$body)
  } else {
    # Separate path: the only place R's unserialize() is reached.
    if (!isTRUE(trusted))
      stop("ggml_unserialize_model(): this model was stored with ",
           "allow_code = TRUE (it holds R functions). Reading it runs code from ",
           "the input; pass trusted = TRUE only if you wrote it yourself.",
           call. = FALSE)
    nn_ser_unserialize_trusted(env$body)
  }
  if (!is.list(payload) || !is.character(payload$model_class) ||
      !identical(as.integer(payload$version), env$format))
    stop("ggml_unserialize_model(): the payload is not a ggmlR model",
         call. = FALSE)
  payload
}

nn_ser_unserialize_trusted <- function(body) unserialize(body)

# Check the envelope -- magic, schema, codec, format, lengths, CRC -- before
# anything in the payload is looked at. Returns list(codec, format, version,
# body).
nn_ser_open <- function(x) {
  fail <- function(...) stop("ggml_unserialize_model(): ", ..., call. = FALSE)
  if (!is.raw(x)) fail("'x' must be a raw vector from ggml_serialize_model()")
  n <- length(x)
  if (n < 24L || !identical(x[1:8], NN_SER_MAGIC))
    fail("not a serialized ggmlR model (bad magic)")
  rd_int <- function(off) readBin(x[off + 1:4], "integer", size = 4L, endian = "little")
  schema <- rd_int(8L)
  if (schema > NN_SER_SCHEMA)
    fail(sprintf("envelope schema %d is newer than this ggmlR reads (%d); update ggmlR",
                 schema, NN_SER_SCHEMA))
  if (schema < 1L) fail(sprintf("invalid envelope schema %d", schema))
  codec  <- rd_int(12L)
  if (!codec %in% c(NN_SER_CODEC_SAFE, NN_SER_CODEC_TRUSTED))
    fail(sprintf("unknown codec %d", codec))
  format <- rd_int(16L)
  vlen   <- rd_int(20L)
  if (is.na(vlen) || vlen < 0L || vlen > 64L) fail("invalid version string length")
  if (n < 24L + vlen + 12L) fail("truncated header")
  ver <- rawToChar(x[24L + seq_len(vlen)])
  if (is.na(format) || format < 2L) fail(sprintf("invalid model format %d", format))
  if (format > NN_MODEL_FORMAT)
    fail(sprintf("model format %d, written by ggmlR %s, is newer than this ggmlR reads (%d); update ggmlR",
                 format, ver, NN_MODEL_FORMAT))
  off <- 24L + vlen
  plen <- readBin(x[off + 1:8], "double", size = 8L, endian = "little")
  crc  <- nn_ser_int_to_crc(readBin(x[off + 8L + 1:4], "integer", size = 4L,
                                    endian = "little"))
  avail <- n - (off + 12L)
  if (!is.finite(plen) || plen < 0 || plen != floor(plen))
    fail("invalid payload length")
  if (plen > avail)
    fail(sprintf("truncated: the payload is %.0f byte(s), only %d present", plen, avail))
  if (plen < avail)
    fail(sprintf("%.0f trailing byte(s) after the payload", avail - plen))
  body <- x[off + 12L + seq_len(plen)]
  if (.Call("R_ggml_crc32", body, PACKAGE = "ggmlR") != crc)
    fail("CRC-32 mismatch: the data is corrupted")
  list(codec = codec, format = format, version = ver, body = body)
}
