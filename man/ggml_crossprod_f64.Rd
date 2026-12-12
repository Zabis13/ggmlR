\name{ggml_crossprod_f64}
\alias{ggml_crossprod_f64}
\alias{ggml_tcrossprod_f64}
\title{Double-precision cross products on Vulkan}
\usage{
ggml_crossprod_f64(A, B = NULL, device = "auto")

ggml_tcrossprod_f64(A, B = NULL, device = "auto")
}
\arguments{
\item{A}{Numeric matrix.}
\item{B}{Numeric matrix with the same number of rows (crossprod) or columns
(tcrossprod) as A. Defaults to A.}
\item{device}{See \code{\link{ggml_matmul_f64}}.}
}
\value{A double matrix as in \code{crossprod} or \code{tcrossprod}.}
\description{Compute cross products in FP64 with a CPU fallback.}
