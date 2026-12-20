#' Deterministic binary32 polar angle
#'
#' Compute elementwise angles in radians with a shared CPU and Vulkan
#' approximation. Both signs of zero select the same axis. A pair of
#' zeros gives positive zero and the negative x axis gives positive pi.
#' NaNs are canonicalized. Infinite components specify limiting directions.
#' A requested GPU must support FP32 round-to-nearest-even. There is no
#' automatic fallback. The call includes upload and download.
#'
#' @param y,x Equal-length numeric vectors or two raw vectors of native-endian
#'   IEEE binary32 words (four bytes per value).
#' @param backend NULL for CPU or a backend from [ggml_vulkan_init()].
#' @return A numeric vector, or raw binary32 words for raw inputs.
#' @export
ggml_atan2_f32 <- function(y, x, backend = NULL) {
  words <- is.raw(y) && is.raw(x)
  if (!words) {
    if (!is.numeric(y) || !is.numeric(x)) stop("Expected two numeric or two raw vectors")
    y <- writeBin(as.double(y), raw(), size = 4L)
    x <- writeBin(as.double(x), raw(), size = 4L)
  }
  result <- .Call("R_ggml_atan2_f32", y, x, backend, PACKAGE = "ggmlR")
  if (words) result else readBin(result, "double", length(result) / 4, size = 4L)
}
