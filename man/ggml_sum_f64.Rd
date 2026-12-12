\name{ggml_sum_f64}
\alias{ggml_sum_f64}
\alias{ggml_dot_f64}
\alias{ggml_mean_f64}
\alias{ggml_cumsum_f64}
\title{Double-precision reductions and cumulative sums on Vulkan}
\usage{
ggml_sum_f64(x, device = "auto")

ggml_dot_f64(x, y, device = "auto")

ggml_mean_f64(x, device = "auto")

ggml_cumsum_f64(x, device = "auto")
}
\arguments{
\item{x}{Numeric vector.}
\item{y}{Numeric vector of the same length as x.}
\item{device}{One of "auto", "gpu" or "cpu". Auto uses the same size
threshold as matrix multiplication, counting one operation per element.}
}
\value{A double scalar, or a double vector for cumulative sums.}
\description{Parallel summation can differ from sequential R arithmetic by rounding.
Empty or non-finite inputs and unavailable FP64 devices use the CPU.}
