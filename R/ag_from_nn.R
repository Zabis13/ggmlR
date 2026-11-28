# ag_from_nn(): a sequential nn_* model as ag_* modules.
#
# The two APIs run on different engines -- nn_* builds one static ggml graph
# trained by ggml-opt, ag_* records a tape with its own backward, optimizers
# and capture -- so a model mixing their layers runs on one of them. This puts
# it on ag_*: each nn_* layer becomes the equivalent ag_* module, with the
# weights copied when the model has them, and the result is an ordinary
# ag_sequential that can be combined with any other ag_* module.
#
# Layouts. ag_* tensors are [features, batch]; nn_* takes x as [batch, ...].
# Per sample, a conv input or output is flattened in ggml order -- W fastest,
# then H, then C -- in both, which is why flatten and reshape become nothing.

#' Convert a sequential nn_* model to ag_* modules
#'
#' Builds an \code{\link{ag_sequential}} whose modules compute what the layers
#' of a \code{\link{ggml_model_sequential}} model compute, so the model can be
#' combined with \code{ag_*} modules and trained with the \code{ag_*} tools
#' (optimizers, graph backward, \code{\link{ag_capture_step}}).
#'
#' @details
#' \strong{Input layout.} \code{ag_*} modules take \code{[features, batch]}:
#' pass \code{t(x)} where \code{ggml_fit()} / \code{ggml_predict()} take
#' \code{x}. For a convolutional model each column is one sample flattened in
#' ggml order (W fastest, then H, then C): for \code{x} given to
#' \code{ggml_predict()} as an array \code{[N, H, W, C]}, that is
#' \code{matrix(aperm(x, c(3, 2, 4, 1)), ncol = N)}.
#'
#' \strong{Weights.} A model that has weights -- they are created by the first
#' \code{ggml_fit()}, \code{ggml_evaluate()} or \code{ggml_predict()}, not by
#' \code{\link{ggml_compile}} -- has them copied, so the converted model
#' computes the same function. Otherwise only the architecture is converted,
#' initialised as \code{ag_*} layers initialise (not as \code{nn_*} would).
#' Either way the first layer must declare \code{input_shape}. Layers built with
#' \code{trainable = FALSE} give parameters with \code{requires_grad = FALSE}.
#'
#' \strong{Layers.}
#' \describe{
#'   \item{dense}{\code{\link{ag_linear}} (not \code{time_distributed}).}
#'   \item{conv_2d}{\code{\link{ag_conv2d_layer}}, \code{"valid"} or
#'     \code{"same"} padding as \code{nn_*} computes it.}
#'   \item{flatten, reshape}{nothing: the flattened order is already the same.}
#'   \item{max_pooling_2d}{\code{\link{ag_max_pool2d}} with the same window
#'     and strides.}
#'   \item{global_max_pooling_2d, global_average_pooling_2d}{\code{ag_max_pool2d}
#'     / \code{\link{ag_avg_pool2d}} over the whole image, giving \code{[C, N]}.}
#'   \item{batch_norm}{\code{\link{ag_batch_norm}} on a feature vector only.
#'     The running statistics are copied; \code{nn_*} calibrates them after
#'     fitting, \code{ag_*} then updates them by moving average
#'     (\code{momentum} 0.1) while training.}
#'   \item{layer_norm, rms_norm}{\code{\link{ag_layer_norm}},
#'     \code{\link{ag_rms_norm}}, on a feature vector only.}
#'   \item{dropout}{\code{\link{ag_dropout}} with the same \code{rate} (the
#'     probability of dropping). In training \code{ag_dropout} drops at random
#'     and scales by \code{1 / (1 - rate)}; an \code{nn_*} dropout without
#'     \code{stochastic = TRUE} only scales by \code{1 - rate}. In evaluation
#'     both are the identity.}
#' }
#' Activations: \code{relu}, \code{sigmoid}, \code{tanh}, \code{silu}, and
#' \code{softmax} after a dense layer. Anything else -- conv_1d,
#' embedding, lstm, gru, permute, batch_norm after a convolution, other
#' activations -- is an error naming the layer.
#'
#' @param model A model from \code{\link{ggml_model_sequential}}.
#' @return An \code{\link{ag_sequential}} in training mode; call
#'   \code{\link{ag_eval}} on it to compare with \code{ggml_predict()}.
#' @seealso \code{\link{ag_sequential}}, \code{\link{ggml_model_sequential}}
#' @export
#' @examples
#' \donttest{
#' m <- ggml_model_sequential() |>
#'   ggml_layer_dense(8L, activation = "relu", input_shape = 4L) |>
#'   ggml_layer_dense(3L, activation = "softmax")
#' m <- ggml_compile(m, optimizer = "adam", loss = "categorical_crossentropy")
#' x <- matrix(rnorm(64 * 4), 64, 4)             # 64 samples, nn layout
#' y <- diag(3)[sample(3, 64, replace = TRUE), ]
#' m <- ggml_fit(m, x, y, epochs = 1, batch_size = 16, verbose = 0)
#' net <- ag_eval(ag_from_nn(m))                 # weights copied
#' p <- net$forward(ag_tensor(t(x)))             # [3, 64], ag layout
#' # a mixed model: the converted layers, then an ag_* head
#' mixed <- ag_sequential(ag_from_nn(m), ag_linear(3L, 2L))
#' }
ag_from_nn <- function(model) {
  if (!inherits(model, "ggml_sequential_model"))
    stop("ag_from_nn(): `model` must come from ggml_model_sequential(); got class '",
         paste(class(model), collapse = "/"), "'", call. = FALSE)
  if (!length(model$layers))
    stop("ag_from_nn(): the model has no layers", call. = FALSE)
  if (is.null(model$input_shape))
    stop("ag_from_nn(): the first layer has no input_shape, so the shapes of ",
         "the others are unknown; give input_shape", call. = FALSE)
  model <- nn_infer_shapes(model)
  # ggml_compile() does not create the weights -- the first fit / evaluate /
  # predict does. Weights are copied when the layers have them. An unfitted
  # layer has the slots, holding NULL (list(weight = NULL, bias = NULL)).
  has_w <- any(vapply(model$layers, function(l)
    any(!vapply(l$weights, is.null, logical(1))), logical(1)))
  mods <- list()
  for (i in seq_along(model$layers)) {
    for (m in .ag_from_nn_layer(model$layers[[i]], i, has_w))
      mods[[length(mods) + 1L]] <- m
  }
  if (!length(mods))
    stop("ag_from_nn(): no layer computes anything (only flatten / reshape)",
         call. = FALSE)
  ag_sequential(mods)
}

# One nn_* layer -> a list of ag_* modules (empty for flatten / reshape; a
# layer and its activation for conv_2d with an activation).
.ag_from_nn_layer <- function(l, i, has_w) {
  what <- sprintf("layer %d ('%s', %s)", i, l$name %||% l$type, l$type)
  unsupported <- function(why)
    stop("ag_from_nn(): ", what, " ", why, call. = FALSE)
  w <- function(nm) {
    t <- l$weights[[nm]]
    if (is.null(t)) unsupported(paste0("has no '", nm, "' weight"))
    ggml_backend_tensor_get_data(t)
  }
  ishape <- as.integer(l$input_shape)
  if (!length(ishape)) unsupported("has no known input shape")
  one_d <- function() {
    if (length(ishape) != 1L)
      unsupported(sprintf(paste0("takes an input of shape c(%s); only a feature ",
                                 "vector is supported by ag_from_nn() for now"),
                          paste(ishape, collapse = ", ")))
    ishape
  }
  act <- l$config$activation
  if (identical(act, "linear")) act <- NULL
  if (!is.null(act) && !act %in% c("relu", "sigmoid", "tanh", "silu", "softmax"))
    unsupported(sprintf("has activation '%s', which has no ag_* counterpart", act))

  mods <- switch(l$type,
    dense = {
      if (isTRUE(l$config$time_distributed))
        unsupported("is time_distributed, which is not supported")
      fan_in <- as.integer(prod(ishape))
      units  <- as.integer(l$config$units)
      in_lin <- if (!is.null(act) && act != "silu") act else NULL
      lin <- ag_linear(fan_in, units, activation = in_lin)
      if (has_w) {
        # ggml weight [fan_in, units] (ne0 = fan_in) -> ag W [units, fan_in]
        .ag_opt_store_weight(lin$W, t(matrix(w("weight"), fan_in, units)))
        .ag_opt_store_weight(lin$b, matrix(w("bias"), units, 1L))
      }
      c(list(lin), if (identical(act, "silu")) list(.ag_activation_module("silu")))
    },
    conv_2d = {
      if (identical(act, "softmax"))
        unsupported(paste0("has a softmax activation, which nn_* takes over the ",
                           "width axis only; not supported"))
      H <- ishape[1L]; W <- ishape[2L]; C <- ishape[3L]
      k  <- as.integer(l$config$kernel_size)      # c(kh, kw)
      s  <- as.integer(l$config$strides)          # c(sh, sw)
      p  <- if (identical(l$config$padding, "same")) as.integer(floor(k / 2)) else c(0L, 0L)
      OC <- as.integer(l$config$filters)
      conv <- ag_conv2d_layer(C, OC, kernel_size = k, in_hw = c(H, W),
                              stride = s, padding = p)
      if (has_w) {
        # ggml kernel [KW, KH, IC, OC] -> ag weight [OC, K], K in im2col order
        # (KW fastest, then KH, then IC) -- the same flattening
        K <- k[1L] * k[2L] * C
        .ag_opt_store_weight(conv$weight, t(matrix(w("kernel"), K, OC)))
        .ag_opt_store_weight(conv$bias, matrix(w("bias"), OC, 1L))
      }
      c(list(conv), if (!is.null(act)) list(.ag_activation_module(act)))
    },
    max_pooling_2d = {
      H <- ishape[1L]; W <- ishape[2L]; C <- ishape[3L]
      list(.ag_pool_module("max", c(C, H, W), as.integer(l$config$pool_size),
                           as.integer(l$config$strides)))
    },
    global_max_pooling_2d = ,
    global_average_pooling_2d = {
      # one window over the whole image: [C*H*W, N] -> [C, N], as nn_* does
      H <- ishape[1L]; W <- ishape[2L]; C <- ishape[3L]
      pool <- if (l$type == "global_max_pooling_2d") "max" else "avg"
      list(.ag_pool_module(pool, c(C, H, W), c(H, W), c(H, W)))
    },
    flatten = ,
    reshape = list(),
    batch_norm = {
      F <- one_d()
      bn <- ag_batch_norm(F, eps = l$config$eps %||% 1e-5)
      if (has_w) {
        .ag_opt_store_weight(bn$gamma, matrix(w("gamma"), F, 1L))
        .ag_opt_store_weight(bn$beta,  matrix(w("beta"),  F, 1L))
        bn$running_mean <- matrix(w("running_mean"), F, 1L)
        bn$running_var  <- matrix(w("running_var"),  F, 1L)
      }
      list(bn)
    },
    layer_norm = ,
    rms_norm = {
      F <- one_d()
      ctor <- if (l$type == "layer_norm") ag_layer_norm else ag_rms_norm
      nm <- ctor(F, eps = l$config$eps %||% 1e-5)
      if (has_w) {
        .ag_opt_store_weight(nm$gamma, matrix(w("gamma"), F, 1L))
        .ag_opt_store_weight(nm$beta,  matrix(w("beta"),  F, 1L))
      }
      list(nm)
    },
    dropout = list(ag_dropout(l$config$rate)),
    unsupported("has no ag_* counterpart in ag_from_nn() yet")
  )

  if (identical(l$trainable, FALSE)) {
    for (m in mods) for (p in .layer_params(m)) p$requires_grad <- FALSE
  }
  mods
}

# A parameter-free module pooling images laid out as [C*H*W, N].
.ag_pool_module <- function(pool, in_shape, kernel_size, stride) {
  fn <- if (pool == "max") ag_max_pool2d else ag_avg_pool2d
  env <- new.env(parent = emptyenv())
  env$name       <- sprintf("%s_pool2d(%s)", pool, paste(kernel_size, collapse = "x"))
  env$training   <- TRUE
  env$forward    <- function(x) fn(x, in_shape = in_shape, kernel_size = kernel_size,
                                   stride = stride)
  env$parameters <- function() list()
  class(env) <- c("ag_pool2d", "ag_layer")
  env
}

# A parameter-free module applying one activation (after a converted conv_2d,
# or silu after a dense layer, which ag_linear has no option for).
.ag_activation_module <- function(act) {
  fn <- switch(act, relu = ag_relu, sigmoid = ag_sigmoid, tanh = ag_tanh,
               silu = ag_silu, softmax = ag_softmax,
               stop("ag_from_nn(): no ag_* activation '", act, "'", call. = FALSE))
  env <- new.env(parent = emptyenv())
  env$name       <- act
  env$training   <- TRUE
  env$forward    <- function(x) fn(x)
  env$parameters <- function() list()
  class(env) <- c("ag_activation", "ag_layer")
  env
}
