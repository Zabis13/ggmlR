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
#' \code{matrix(aperm(x, c(3, 2, 4, 1)), ncol = N)}. A sequence (input of a
#' \code{conv_1d} model, \code{c(L, C)}) is flattened with \code{C} fastest:
#' for an array \code{[N, L, C]} that is
#' \code{matrix(aperm(x, c(3, 2, 1)), ncol = N)}.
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
#'   \item{conv_1d}{\code{\link{ag_conv2d_layer}} on a one-row image, with the
#'     axes permuted around it so the sequence keeps the \code{nn_*} layout
#'     (see Input layout); \code{"valid"} or \code{"same"} padding.}
#'   \item{embedding}{\code{\link{ag_embedding}}, as the first layer only. The
#'     input is the 0-based index matrix \code{t(x)}, \code{[seq_len, N]}; the
#'     output is \code{[dim * seq_len, N]}, \code{dim} fastest.}
#'   \item{lstm}{\code{\link{ag_lstm}} (same gate order; the single
#'     \code{nn_*} bias goes to \code{bias_ih}, \code{bias_hh} is zero), tanh /
#'     sigmoid activations only, zero initial state. The input
#'     \code{c(seq_len, input_size)} is one column with \code{input_size}
#'     fastest; the output is the last \code{h} \code{[units, N]}, or with
#'     \code{return_sequences = TRUE} every \code{h}, \code{[units * seq_len, N]}.}
#'   \item{gru}{\code{\link{ag_gru}} with \code{reset_after = FALSE}, the
#'     \code{nn_*} formula (reset before the recurrent product). The gate
#'     blocks are reordered from \code{nn_*}'s (z, r), n to (r, z, n) and the
#'     z rows change sign, since \code{nn_*} keeps \eqn{z} where \code{ag_gru}
#'     keeps \eqn{1 - z}; the bias goes to \code{bias_ih}. Activations, input
#'     and output as for lstm.}
#'   \item{batch_norm}{\code{\link{ag_batch_norm}} per channel: the feature of
#'     a vector, the last axis of a \code{c(L, C)} sequence, \code{C} of a
#'     \code{c(H, W, C)} image, with statistics pooled over every position (as
#'     \code{nn_*} does). The running statistics are copied; \code{nn_*}
#'     calibrates them after fitting, \code{ag_*} then updates them by moving
#'     average (\code{momentum} 0.1) while training.}
#'   \item{layer_norm, rms_norm}{\code{\link{ag_layer_norm}},
#'     \code{\link{ag_rms_norm}}, on a feature vector only.}
#'   \item{dropout}{\code{\link{ag_dropout}} with the same \code{rate} (the
#'     probability of dropping). In training \code{ag_dropout} drops at random
#'     and scales by \code{1 / (1 - rate)}; an \code{nn_*} dropout without
#'     \code{stochastic = TRUE} only scales by \code{1 - rate}. In evaluation
#'     both are the identity.}
#' }
#' Activations: \code{relu}, \code{sigmoid}, \code{tanh}, \code{silu}, and
#' \code{softmax} after a dense layer. Anything else -- permute,
#' an embedding past the first layer, layer_norm / rms_norm on a sequence,
#' other activations -- is an error naming the layer.
#'
#' \strong{Functional models} (\code{\link{ggml_model}}): one input and one
#' output for now. The nodes become one module whose \code{forward(x)} runs
#' them in topological order, each node once however many nodes read it.
#' Layer nodes convert as the layers above; merges are \code{add} (inputs of
#' equal shape, checked at conversion) and \code{concatenate} of feature
#' vectors, in the order the node lists its inputs. A layer applied at several
#' nodes with \code{\link{ggml_apply}} becomes one set of \code{ag_*} modules,
#' so its weights stay shared and \code{parameters()} lists them once; a
#' shared batch_norm then updates its running statistics at every node it is
#' applied at, in training. Errors name the node by name and id. There is no
#' way back: \code{\link{nn_from_ag}} builds sequential models only.
#'
#' @param model A model from \code{\link{ggml_model_sequential}} or
#'   \code{\link{ggml_model}}.
#' @return For a sequential model, an \code{\link{ag_sequential}}; for a
#'   functional model, an \code{ag_graph_from_nn} module with
#'   \code{forward(x)} and \code{parameters()}. Either is in training mode;
#'   call \code{\link{ag_eval}} on it to compare with \code{ggml_predict()}.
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
  if (inherits(model, "ggml_functional_model")) return(.ag_from_nn_functional(model))
  if (!inherits(model, "ggml_sequential_model"))
    stop("ag_from_nn(): `model` must come from ggml_model_sequential() or ",
         "ggml_model(); got class '", paste(class(model), collapse = "/"), "'",
         call. = FALSE)
  if (!length(model$layers))
    stop("ag_from_nn(): the model has no layers", call. = FALSE)
  if (is.null(model$input_shape))
    stop("ag_from_nn(): the first layer has no input_shape, so the shapes of ",
         "the others are unknown; give input_shape", call. = FALSE)
  model <- nn_infer_shapes(model)
  # ggml_compile() does not create the weights -- the first fit / evaluate /
  # predict does. Weights are copied when the layers have them. An unfitted
  # layer has the slots, holding NULL (list(weight = NULL, bias = NULL)).
  # A model loaded by ggml_load_model() carries R vectors (weights_data) and
  # no tensors until it is fitted again; the graph builder reads the vectors
  # first, and so does this.
  has_w <- any(vapply(model$layers, function(l)
    length(l$weights_data) > 0L || any(!vapply(l$weights, is.null, logical(1))),
    logical(1)))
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
  w <- function(nm) .ag_nn_weight(l$weights_data, l$weights, nm, unsupported)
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

  entry <- .AG_NN_REGISTRY[[l$type]]
  if (is.null(entry) || is.null(entry$to_ag))
    unsupported("has no ag_* counterpart in ag_from_nn() yet")
  cx <- list(l = l, i = i, has_w = has_w, ishape = ishape, act = act, w = w,
             fail = unsupported, one_d = one_d)
  mods <- entry$to_ag(cx)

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
  # read by nn_from_ag(); in_shape c(C, H, W)
  env$pool <- pool; env$in_shape <- in_shape
  env$kernel_size <- kernel_size; env$stride <- stride
  env$forward    <- function(x) fn(x, in_shape = in_shape, kernel_size = kernel_size,
                                   stride = stride)
  env$parameters <- function() list()
  class(env) <- c("ag_pool2d", "ag_layer")
  env
}

# A wrapper module: `inner` holds the parameters (and the training flag, which
# ag_train / ag_eval set on this wrapper and it passes on), `fwd` the layout
# around inner$forward.
.ag_wrap_module <- function(name, cls, inner, fwd, meta = list()) {
  env <- new.env(parent = emptyenv())
  env$name       <- name
  env$inner      <- inner
  env$meta       <- meta     # the nn_* layer it stands for, read by nn_from_ag()
  makeActiveBinding("training", function(value) {
    if (missing(value)) inner$training else inner$training <- value
  }, env)
  env$forward    <- fwd
  env$parameters <- function() .layer_params(inner)
  class(env) <- c(cls, "ag_layer")
  env
}

# conv_1d: x [C*L, N] laid out as nn_* does (C fastest) -> [L*C] for the 1-row
# conv2d -> its [OL*OC] -> back to [OC*OL].
.ag_conv1d_module <- function(conv, C, L) {
  OC <- conv$out_shape[1L]; OL <- conv$out_shape[3L]
  .ag_wrap_module(sprintf("conv1d(%d, %d)", C, OC), "ag_conv1d_from_nn", conv,
    function(x) {
      y <- conv$forward(ag_permute(x, c(C, L), c(2L, 1L)))
      ag_permute(y, c(OL, OC), c(2L, 1L))
    }, meta = list(type = "conv_1d", in_shape = c(L, C)))
}

# embedding: indices [seq_len, N] -> ag_embedding's [dim, seq_len*N] -> one
# column per sample [dim*seq_len, N] (the same memory: dim fastest, then seq).
.ag_embedding_module <- function(emb, seq_len) {
  .ag_wrap_module(emb$name, "ag_embedding_from_nn", emb, function(x) {
    ag_reshape(emb$forward(x), emb$dim * seq_len, -1L)
  }, meta = list(type = "embedding", in_shape = seq_len))
}

# lstm / gru: x [in*T, N] (in fastest, as nn_* keeps a sequence) -> T steps
# [in, N] -> the last h [U, N], or every h as [U*T, N] (U fastest, as nn_*
# returns a sequence). The steps are joined in one node, [U, T*N] (t-major),
# then reordered to (U, T, N) in one permute over the whole batch.
.ag_rnn_module <- function(rnn, inp, T_, U, return_sequences) {
  .ag_wrap_module(sprintf("%s(%d, %d)", rnn$cell$kind, inp, U), "ag_rnn_from_nn", rnn,
    function(x) {
      xs <- lapply(seq_len(T_), function(t) ag_slice_rows(x, (t - 1L) * inp, inp))
      hs <- rnn$forward(xs)$outputs
      if (!return_sequences) return(hs[[T_]])
      if (T_ == 1L) return(hs[[1L]])
      all_h <- ag_concat_cols(hs)                          # [U, T*N]
      # the batch from x's shape, without a download from the device
      N <- if (is_ag_tensor(x) && identical(x$device, "gpu"))
             as.integer(.ag_dim(.ag_operand(x))[2L]) else NCOL(.ag_data(x))
      flat <- ag_reshape(all_h, U * N * T_, 1L)
      ag_reshape(ag_permute(flat, c(U, N, T_), c(1L, 3L, 2L)), U * T_, N)
    }, meta = list(type = rnn$cell$kind, in_shape = c(T_, inp),
                   return_sequences = return_sequences))
}

# batch_norm over channels of a sequence c(L, C) ([C*L, N], C fastest: a
# reshape to [C, L*N]) or an image c(H, W, C) ([W*H*C, N], C slowest: permuted
# to C fastest first), so ag_batch_norm pools over positions and batch.
.ag_channel_bn_module <- function(bn, ishape) {
  F <- ishape[length(ishape)]
  P <- as.integer(prod(ishape[-length(ishape)]))
  img <- length(ishape) == 3L
  .ag_wrap_module(sprintf("batch_norm(%d, channels)", F), "ag_channel_bn_from_nn", bn,
    function(x) {
      if (img) x <- ag_permute(x, c(P, F), c(2L, 1L))
      y <- ag_reshape(bn$forward(ag_reshape(x, F, -1L)), F * P, -1L)
      if (img) ag_permute(y, c(F, P), c(2L, 1L)) else y
    }, meta = list(type = "batch_norm", in_shape = ishape))
}

# A parameter-free module applying one activation (after a converted conv_2d,
# or silu after a dense layer, which ag_linear has no option for).
.ag_activation_module <- function(act) {
  fn <- switch(act, relu = ag_relu, sigmoid = ag_sigmoid, tanh = ag_tanh,
               silu = ag_silu, softmax = ag_softmax,
               stop("ag_from_nn(): no ag_* activation '", act, "'", call. = FALSE))
  env <- new.env(parent = emptyenv())
  env$name       <- act
  env$activation <- act
  env$training   <- TRUE
  env$forward    <- function(x) fn(x)
  env$parameters <- function() list()
  class(env) <- c("ag_activation", "ag_layer")
  env
}
