# Timing of the image augmentation functions and of the per-epoch rewrite that
# ggml_fit(augment = ) does, on CIFAR-sized data by default.
#
# Usage:  Rscript inst/scripts/bench_augment.R [n_images]   (default 50000)
#
# Memory: the data are n x 32 x 32 x 3 doubles -- 1.2 GB for 50000 -- and the
# augmentations and the epoch rewrite hold several copies at once; expect a
# peak of about 5-6 GB at the default size. Pass a smaller n on a machine with
# less free RAM.
#
# Baseline, 50000 x 32 x 32 x 3, Ryzen (B450), seconds:
#                               R only   C kernels   C, pointers hoisted
#   flip (h, p = 0.5)             1.57      1.25        0.63
#   crop (padding = 4)            8.52      3.99        2.46
#   rotate (k = 0:3)              3.31      1.67        1.00
#   crop + flip (augmenter)      10.22      5.23        3.09
#   epoch rewrite (crop+flip)    17.84      7.23        5.11
# "R only": aperm/indexing in R. "C kernels": flip/crop/rotate and the layout
# change in C, R API accessors called per element. Last column: data pointers
# taken once per call.

library(ggmlR)

args <- commandArgs(trailingOnly = TRUE)
n <- if (length(args)) as.integer(args[[1L]]) else 50000L
if (is.na(n) || n < 1L) stop("n_images must be a positive integer")
cat(sprintf("images: %d x 32 x 32 x 3 (%.2f GB as double)\n",
            n, n * 32 * 32 * 3 * 8 / 1024^3))

set.seed(1)
x <- array(runif(n * 32 * 32 * 3), c(n, 32, 32, 3))

tm <- function(label, expr) {
  gc()
  t <- system.time(expr)[["elapsed"]]
  cat(sprintf("%-28s %6.2f s\n", label, t))
}

tm("flip (h, p = 0.5)",       ggml_augment_flip(x))
tm("crop (padding = 4)",      ggml_augment_crop(x, padding = 4))
tm("rotate (k = 0:3)",        ggml_augment_rotate(x))
aug <- ggml_augmenter(function(x) ggml_augment_crop(x, 4),
                      function(x) ggml_augment_flip(x))
tm("crop + flip (augmenter)", aug(x))

# The per-epoch path inside ggml_fit(): ggml layout -> R layout, augment,
# back to ggml layout (a fresh copy of the whole data).
flat <- as.vector(aperm(x, c(3, 2, 4, 1)))
rm(x); invisible(gc())
tm("epoch rewrite (crop+flip)",
   ggmlR:::.aug_epoch_flat(flat, 32 * 32 * 3, c(32, 32, 3), seq_len(n), aug))
