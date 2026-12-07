# Image data augmentation for ggml_fit(augment = ) and generators.
#
# All functions take and return an R array [N, H, W, C] (sample first, the
# layout ggml_fit() takes for image models); the conversion to ggml's
# [W, H, C, N] happens after augmentation. Randomness is per sample and comes
# from R's RNG with no hidden seeds, so set.seed() reproduces a run. Draw order
# inside each function is fixed and documented.

.aug_check_images <- function(x, what) {
  if (!is.array(x) || length(dim(x)) != 4L || !is.numeric(x)) {
    stop(what, ": 'x' must be a numeric array [N, H, W, C] of images; got ",
         if (is.null(dim(x))) class(x)[1L] else
           paste0(length(dim(x)), " dimension(s)"), ".", call. = FALSE)
  }
  invisible(NULL)
}

.aug_check_prob <- function(p, what) {
  if (!is.numeric(p) || length(p) != 1L || !is.finite(p) || p < 0 || p > 1)
    stop(what, ": 'p' must be a probability in [0, 1].", call. = FALSE)
  invisible(NULL)
}

#' Random Image Flips
#'
#' Flips each image of a batch horizontally and/or vertically, independently
#' with probability \code{p}.
#'
#' Random numbers: \code{runif(N)} for the horizontal decision, then
#' \code{runif(N)} for the vertical one, each only when that axis is enabled.
#' \code{p = 0} returns \code{x} unchanged (the draws still happen, so the RNG
#' stream does not depend on \code{p}).
#'
#' @param x Numeric array \code{[N, H, W, C]}.
#' @param horizontal Flip left-right (the W axis).
#' @param vertical Flip top-bottom (the H axis).
#' @param p Probability of flipping each image along each enabled axis.
#' @return An array of the same shape and storage mode as \code{x}.
#' @family augmentation
#' @export
#' @examples
#' x <- array(runif(2 * 4 * 4 * 3), c(2, 4, 4, 3))
#' y <- ggml_augment_flip(x, p = 1)
#' all.equal(y[1, , , ], x[1, , 4:1, ])
ggml_augment_flip <- function(x, horizontal = TRUE, vertical = FALSE, p = 0.5) {
  .aug_check_images(x, "ggml_augment_flip")
  .aug_check_prob(p, "ggml_augment_flip")
  n <- dim(x)[1L]
  fh <- if (isTRUE(horizontal)) stats::runif(n) < p
  fv <- if (isTRUE(vertical))   stats::runif(n) < p
  if (!any(fh) && !any(fv)) return(x)
  .Call("R_aug_flip", .aug_storage(x), fh, fv, PACKAGE = "ggmlR")
}

# The C kernels take double or integer arrays with an integer dim attribute.
.aug_storage <- function(x) {
  if (!is.double(x) && !is.integer(x)) storage.mode(x) <- "double"
  if (!is.integer(dim(x))) dim(x) <- as.integer(dim(x))
  x
}

#' Random Crops with Zero Padding
#'
#' Pads each image by \code{padding} zeros on every side and cuts a random
#' \code{H x W} window back out, i.e. shifts the image by up to \code{padding}
#' pixels in each direction. The shape is unchanged (the CIFAR recipe).
#'
#' Random numbers: \code{sample.int(2 * padding + 1, N, replace = TRUE)} for
#' the vertical offset, then the same for the horizontal one. \code{padding = 0}
#' returns \code{x} unchanged and draws nothing. The shift itself is done in C
#' in one pass over the data.
#'
#' @param x Numeric array \code{[N, H, W, C]}.
#' @param padding Maximum shift in pixels, a whole number \code{>= 0}.
#' @return An array of the same shape and storage mode as \code{x}.
#' @family augmentation
#' @export
#' @examples
#' x <- array(runif(8 * 32 * 32 * 3), c(8, 32, 32, 3))
#' y <- ggml_augment_crop(x, padding = 4)
#' identical(dim(y), dim(x))
ggml_augment_crop <- function(x, padding = 4L) {
  .aug_check_images(x, "ggml_augment_crop")
  if (!is.numeric(padding) || length(padding) != 1L || !is.finite(padding) ||
      padding < 0 || padding != round(padding))
    stop("ggml_augment_crop: 'padding' must be a whole number >= 0.", call. = FALSE)
  padding <- as.integer(padding)
  if (padding == 0L) return(x)
  n <- dim(x)[1L]
  dy <- sample.int(2L * padding + 1L, n, replace = TRUE) - 1L
  dx <- sample.int(2L * padding + 1L, n, replace = TRUE) - 1L
  .Call("R_aug_crop", .aug_storage(x), as.integer(dy), as.integer(dx), padding,
        PACKAGE = "ggmlR")
}

#' Random Rotations by Multiples of 90 Degrees
#'
#' Rotates each image counter-clockwise by \code{90 * k} degrees, \code{k}
#' drawn per image from \code{k}. Exact (no interpolation). Rotations by 90 or
#' 270 degrees swap height and width, so they need square images; on
#' non-square images only \code{k} in \code{c(0, 2)} is accepted.
#'
#' Direction: viewing an image as rows (H, top to bottom) by columns (W, left
#' to right), \code{k = 1} turns its top row into its left column, read bottom
#' to top -- \code{[[1, 2], [3, 4]]} becomes \code{[[2, 4], [1, 3]]}.
#'
#' Random numbers: one \code{sample.int(length(k), N, replace = TRUE)}.
#'
#' @param x Numeric array \code{[N, H, W, C]}.
#' @param k Allowed quarter turns, a subset of \code{0:3}; drawn uniformly.
#' @return An array of the same shape and storage mode as \code{x}.
#' @family augmentation
#' @export
#' @examples
#' x <- array(matrix(1:4, 2, byrow = TRUE), c(1, 2, 2, 1))  # [[1, 2], [3, 4]]
#' ggml_augment_rotate(x, k = 1L)[1, , , 1]                   # [[2, 4], [1, 3]]
ggml_augment_rotate <- function(x, k = 0:3) {
  .aug_check_images(x, "ggml_augment_rotate")
  if (!is.numeric(k) || !length(k) || anyNA(k) || any(!k %in% 0:3))
    stop("ggml_augment_rotate: 'k' must be quarter turns from 0:3.", call. = FALSE)
  k <- as.integer(k)
  d <- dim(x); n <- d[1L]; h <- d[2L]; w <- d[3L]
  if (h != w && any(k %% 2L == 1L))
    stop("ggml_augment_rotate: images are ", h, " x ", w, "; rotating by 90 ",
         "or 270 degrees would change the shape. Use k = c(0, 2) or square ",
         "images.", call. = FALSE)
  kk <- k[sample.int(length(k), n, replace = TRUE)]
  if (all(kk == 0L)) return(x)
  # new[i, j] = old[j, W+1-i] (k = 1), old[H+1-i, W+1-j] (2), old[H+1-j, i] (3)
  .Call("R_aug_rotate", .aug_storage(x), as.integer(kk), PACKAGE = "ggmlR")
}

#' Chain Augmentations
#'
#' Combines augmentation functions into one \code{function(x)} that applies
#' them in the order given, for \code{ggml_fit(augment = )} or a generator.
#' Nothing is seeded: each step draws from R's RNG in turn.
#'
#' @param ... Functions of one argument, an array \code{[N, H, W, C]},
#'   returning an array of the same shape -- e.g.
#'   \code{function(x) ggml_augment_crop(x, 4)}.
#' @return A function of one argument.
#' @family augmentation
#' @export
#' @examples
#' aug <- ggml_augmenter(
#'   function(x) ggml_augment_crop(x, padding = 4),
#'   function(x) ggml_augment_flip(x)
#' )
#' x <- array(runif(4 * 8 * 8 * 3), c(4, 8, 8, 3))
#' identical(dim(aug(x)), dim(x))
ggml_augmenter <- function(...) {
  fs <- list(...)
  if (!length(fs) || !all(vapply(fs, is.function, logical(1))))
    stop("ggml_augmenter: every argument must be a function of one argument.",
         call. = FALSE)
  function(x) {
    for (f in fs) x <- f(x)
    x
  }
}

# ---------------------------------------------------------------------------
# ggml_fit(augment = ): applied once per epoch to the training rows of the
# data already laid out for ggml, so it sits after every slicing ggml_fit does
# (sample weights, dropped tail, appended validation_data) and before the
# upload. Validation rows are never touched.
# ---------------------------------------------------------------------------

# Validates the augment argument against the model; image models only.
.aug_check_fit <- function(augment, input_shape, int_input, what = "ggml_fit") {
  if (is.null(augment)) return(invisible(NULL))
  if (!is.function(augment))
    stop(what, ": 'augment' must be a function(x) of an array [N, H, W, C].",
         call. = FALSE)
  if (length(input_shape) != 3L || isTRUE(int_input))
    stop(what, ": 'augment' is for image inputs (input_shape c(H, W, C)); ",
         "this model's input has shape c(", paste(input_shape, collapse = ", "),
         ").", call. = FALSE)
  invisible(NULL)
}

# One epoch's data: `flat` is the ggml-layout vector, `stride` values per
# sample (the first `ne` of which are the image), `idx` the 1-based training
# samples. Returns a new vector; `flat` itself is left as it is, so every
# epoch augments the original data rather than the previous epoch's.
.aug_epoch_flat <- function(flat, stride, input_shape, idx, augment) {
  shp <- as.integer(input_shape)
  idx <- as.integer(sort(idx))         # row order fixes the RNG order
  if (!is.double(flat)) flat <- as.double(flat)
  # ggml layout -> R [n, H, W, C], in C (no aperm copies).
  xr <- .Call("R_aug_gather", flat, as.double(stride), shp, idx, PACKAGE = "ggmlR")
  xa <- augment(xr)
  if (!is.array(xa) || !identical(dim(xa), dim(xr)) ||
      !identical(storage.mode(xa), storage.mode(xr)))
    stop("ggml_fit: 'augment' must return an array of the same shape [",
         paste(dim(xr), collapse = ", "), "] and storage mode (",
         storage.mode(xr), ") as its input; got ",
         if (is.null(dim(xa))) class(xa)[1L]
         else paste0("[", paste(dim(xa), collapse = ", "), "] ", storage.mode(xa)),
         ".", call. = FALSE)
  rm(xr)
  # R [n, H, W, C] -> a fresh copy of the ggml-layout data with those rows
  # replaced; `flat` (the original) is left as it is.
  out <- .Call("R_aug_scatter", flat, as.double(stride), shp, idx, xa,
               PACKAGE = "ggmlR")
  rm(xa)
  out
}

# A before_epoch hook for ggml_fit_opt()/ggml_fit_opt_multi(): rewrites the
# dataset with this epoch's augmented training rows. The training rows are the
# first idata_split entries of the dataset's permutation -- after the one-off
# shuffle_all they are scattered, so they are looked up, not assumed.
.aug_dataset_hook <- function(augment, flat, input_shape, dataset) {
  if (is.null(augment)) return(NULL)
  force(flat); force(input_shape); force(dataset)
  ne <- prod(input_shape)
  function(epoch, idata_split) {
    perm <- .Call("R_ggml_opt_dataset_permutation", dataset, PACKAGE = "ggmlR")
    idx <- perm[seq_len(idata_split)]
    v <- .aug_epoch_flat(flat, ne, input_shape, idx, augment)
    ggml_backend_tensor_set_data(ggml_opt_dataset_data(dataset), v)
    rm(v)
    invisible(NULL)
  }
}
