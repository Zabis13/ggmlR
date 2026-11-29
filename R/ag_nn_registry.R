# The nn_* <-> ag_* layer translators: one entry per nn_* layer type, both
# directions side by side, so a layer is added in one place and a one-way
# entry is visible. Internal, not exported. ag_from_nn() (nn -> ag) looks an
# entry up by layer type; nn_from_ag() (ag -> nn) takes the first entry whose
# ag_match() accepts the module. The functional API will use the same entries.
#
# An entry:
#   to_ag(cx)     nn layer -> list of ag modules. cx: l (the layer), i, has_w,
#                 ishape, act, w(name) (a weight as an R vector), fail(why),
#                 one_d().
#   ag_match(m)   TRUE when ag module m is this entry's (NULL: one-way).
#   to_nn(cx)     appends the nn layer. cx: mod, st (st$m, st$rank), first,
#                 fail(why), need_rank(r, why), set_shape(s), add(m, wd),
#                 flat_if_needed().
#
# Weight layouts. ggml is column-major (ne0 fastest), so a ggml [a, b] tensor
# read into R is matrix(v, a, b); ag weights are [out, in]. Each direction is
# the exact inverse of the other: the round trip nn -> ag -> nn returns the
# same vectors (tests/testthat/test-nn-from-ag.R).

.ag_nn_is_linear <- function(m)
  is.list(m) && !is.environment(m) && all(c("W", "b", "forward") %in% names(m))
.ag_nn_meta_is <- function(m, type)
  is.environment(m) && is.list(m$meta) && identical(m$meta$type, type)
.ag_nn_data <- function(p) as.matrix(.ag_data(p))
# One weight of an nn_* layer as an R vector: the saved vector of a model from
# ggml_load_model() first (it wins in the graph builder too), else the tensor
# of a fitted model.
.ag_nn_weight <- function(data, tensors, nm, fail) {
  v <- data[[nm]]
  if (!is.null(v)) return(as.numeric(v))
  t <- tensors[[nm]]
  if (is.null(t)) fail(paste0("has no '", nm, "' weight"))
  ggml_backend_tensor_get_data(t)
}
.ag_nn_check_rnn_acts <- function(cx, kind) {
  if (!identical(cx$l$config$activation %||% "tanh", "tanh") ||
      !identical(cx$l$config$recurrent_activation %||% "sigmoid", "sigmoid"))
    cx$fail(sprintf("has activations other than tanh / sigmoid, which ag_%s fixes", kind))
}
# "valid" / "same" from one axis of an ag convolution, or an error.
.ag_nn_padding <- function(cx, k, p) {
  if (all(p == 0L)) return("valid")
  if (all(k %% 2L == 1L) && all(p == k %/% 2L)) return("same")
  cx$fail(sprintf("has padding c(%s), neither 0 nor floor(k / 2) of an odd kernel",
                  paste(p, collapse = ", ")))
}

.AG_NN_REGISTRY <- list(

  dense = list(
    to_ag = function(cx) {
      l <- cx$l; act <- cx$act
      if (isTRUE(l$config$time_distributed))
        cx$fail("is time_distributed, which is not supported")
      fan_in <- as.integer(prod(cx$ishape))
      units  <- as.integer(l$config$units)
      in_lin <- if (!is.null(act) && act != "silu") act else NULL
      lin <- ag_linear(fan_in, units, activation = in_lin)
      if (cx$has_w) {
        # ggml weight [fan_in, units] (ne0 = fan_in) -> ag W [units, fan_in]
        .ag_opt_store_weight(lin$W, t(matrix(cx$w("weight"), fan_in, units)))
        .ag_opt_store_weight(lin$b, matrix(cx$w("bias"), units, 1L))
      }
      c(list(lin), if (identical(act, "silu")) list(.ag_activation_module("silu")))
    },
    ag_match = .ag_nn_is_linear,
    to_nn = function(cx) {
      mod <- cx$mod
      W <- .ag_nn_data(mod$W); b <- .ag_nn_data(mod$b)
      act <- environment(mod$forward)$activation      # ag_linear keeps it there
      if (!is.null(act) && !act %in% c("relu", "sigmoid", "tanh", "softmax"))
        cx$fail(sprintf("has activation '%s'", act))
      cx$set_shape(ncol(W))
      cx$flat_if_needed()
      cx$add(ggml_layer_dense(cx$st$m, nrow(W), activation = act),
             list(weight = as.vector(t(W)), bias = as.vector(b)))
      cx$st$rank <- 1L
    }
  ),

  conv_2d = list(
    to_ag = function(cx) {
      l <- cx$l; act <- cx$act; ishape <- cx$ishape
      if (identical(act, "softmax"))
        cx$fail(paste0("has a softmax activation, which nn_* takes over the ",
                       "width axis only; not supported"))
      H <- ishape[1L]; W <- ishape[2L]; C <- ishape[3L]
      k  <- as.integer(l$config$kernel_size)      # c(kh, kw)
      s  <- as.integer(l$config$strides)          # c(sh, sw)
      p  <- if (identical(l$config$padding, "same")) as.integer(floor(k / 2)) else c(0L, 0L)
      OC <- as.integer(l$config$filters)
      conv <- ag_conv2d_layer(C, OC, kernel_size = k, in_hw = c(H, W),
                              stride = s, padding = p)
      if (cx$has_w) {
        # ggml kernel [KW, KH, IC, OC] -> ag weight [OC, K], K in im2col order
        # (KW fastest, then KH, then IC) -- the same flattening
        K <- k[1L] * k[2L] * C
        .ag_opt_store_weight(conv$weight, t(matrix(cx$w("kernel"), K, OC)))
        .ag_opt_store_weight(conv$bias, matrix(cx$w("bias"), OC, 1L))
      }
      c(list(conv), if (!is.null(act)) list(.ag_activation_module(act)))
    },
    ag_match = function(m) inherits(m, "ag_conv2d_layer"),
    to_nn = function(cx) {
      mod <- cx$mod
      if (any(mod$dilation != 1L)) cx$fail("has a dilation other than 1")
      pad <- .ag_nn_padding(cx, mod$kernel_size, mod$padding)
      cx$need_rank(3L, "takes an image, but the layer before does not give one")
      C <- mod$in_shape[1L]; H <- mod$in_shape[2L]; Wd <- mod$in_shape[3L]
      cx$set_shape(c(H, Wd, C))
      W <- .ag_nn_data(mod$weight); OC <- nrow(W)
      b <- if (is.null(mod$bias)) rep(0, OC) else as.vector(.ag_nn_data(mod$bias))
      cx$add(ggml_layer_conv_2d(cx$st$m, OC, kernel_size = mod$kernel_size,
                                strides = mod$stride, padding = pad),
             list(kernel = as.vector(t(W)), bias = b))
      cx$st$rank <- 3L
    }
  ),

  max_pooling_2d = list(
    to_ag = function(cx) {
      H <- cx$ishape[1L]; W <- cx$ishape[2L]; C <- cx$ishape[3L]
      list(.ag_pool_module("max", c(C, H, W), as.integer(cx$l$config$pool_size),
                           as.integer(cx$l$config$strides)))
    },
    # a pool over part of the image; an avg one has no nn_* layer
    ag_match = function(m) inherits(m, "ag_pool2d") && !.ag_nn_pool_global(m),
    to_nn = function(cx) {
      mod <- cx$mod
      .ag_nn_pool_shape(cx)
      if (mod$pool != "max")
        cx$fail("is an average pool over part of the image, which nn_* does not have")
      cx$st$m <- ggml_layer_max_pooling_2d(cx$st$m, pool_size = as.integer(mod$kernel_size),
                                           strides = as.integer(mod$stride))
    }
  ),

  global_max_pooling_2d = list(
    to_ag = function(cx) .ag_nn_global_pool_to_ag(cx, "max"),
    ag_match = function(m) inherits(m, "ag_pool2d") && .ag_nn_pool_global(m) && m$pool == "max",
    to_nn = function(cx) {
      .ag_nn_pool_shape(cx)
      cx$st$m <- ggml_layer_global_max_pooling_2d(cx$st$m)
      cx$st$rank <- 1L
    }
  ),

  global_average_pooling_2d = list(
    to_ag = function(cx) .ag_nn_global_pool_to_ag(cx, "avg"),
    ag_match = function(m) inherits(m, "ag_pool2d") && .ag_nn_pool_global(m) && m$pool == "avg",
    to_nn = function(cx) {
      .ag_nn_pool_shape(cx)
      cx$st$m <- ggml_layer_global_average_pooling_2d(cx$st$m)
      cx$st$rank <- 1L
    }
  ),

  # One-way: the flattened order is already the same, so flatten / reshape
  # become nothing; nn_from_ag() puts a flatten back before a dense layer.
  flatten = list(to_ag = function(cx) list(), ag_match = NULL, to_nn = NULL),
  reshape = list(to_ag = function(cx) list(), ag_match = NULL, to_nn = NULL),

  conv_1d = list(
    to_ag = function(cx) {
      l <- cx$l; act <- cx$act; ishape <- cx$ishape
      if (identical(act, "softmax"))
        cx$fail(paste0("has a softmax activation, which nn_* takes over the ",
                       "channels of each position; not supported"))
      if (length(ishape) != 2L) cx$fail("has no c(L, C) input shape")
      L  <- ishape[1L]; C <- ishape[2L]
      k  <- as.integer(l$config$kernel_size)
      s  <- as.integer(l$config$strides)
      p  <- if (identical(l$config$padding, "same")) as.integer(floor(k / 2)) else 0L
      OC <- as.integer(l$config$filters)
      # A 1-row image: ag_conv2d_layer on [L, 1, C] (L fastest); nn_* keeps a
      # sequence as [C, L] (C fastest), hence a permute on each side.
      conv <- ag_conv2d_layer(C, OC, kernel_size = c(1L, k), in_hw = c(1L, L),
                              stride = c(1L, s), padding = c(0L, p))
      if (cx$has_w) {
        # ggml kernel [K, IC, OC] -> ag weight [OC, K*IC] (K fastest, as im2col)
        .ag_opt_store_weight(conv$weight, t(matrix(cx$w("kernel"), k * C, OC)))
        .ag_opt_store_weight(conv$bias, matrix(cx$w("bias"), OC, 1L))
      }
      c(list(.ag_conv1d_module(conv, C, L)),
        if (!is.null(act)) list(.ag_activation_module(act)))
    },
    ag_match = function(m) .ag_nn_meta_is(m, "conv_1d"),
    to_nn = function(cx) {
      inner <- cx$mod$inner
      cx$need_rank(2L, "takes a sequence, but the layer before does not give one")
      cx$set_shape(cx$mod$meta$in_shape)
      if (inner$dilation[2L] != 1L) cx$fail("has a dilation other than 1")
      k <- inner$kernel_size[2L]
      pad <- .ag_nn_padding(cx, k, inner$padding[2L])
      W <- .ag_nn_data(inner$weight); OC <- nrow(W)
      b <- if (is.null(inner$bias)) rep(0, OC) else as.vector(.ag_nn_data(inner$bias))
      cx$add(ggml_layer_conv_1d(cx$st$m, OC, k, strides = inner$stride[2L], padding = pad),
             list(kernel = as.vector(t(W)), bias = b))
      cx$st$rank <- 2L
    }
  ),

  embedding = list(
    to_ag = function(cx) {
      l <- cx$l
      if (cx$i != 1L)
        cx$fail("is not the first layer; ag_from_nn() takes an embedding only there")
      seq_len <- as.integer(prod(cx$ishape))
      emb <- ag_embedding(l$config$vocab_size, l$config$dim)
      if (cx$has_w)
        .ag_opt_store_weight(emb$weight,               # [dim, vocab], both sides
                             matrix(cx$w("weight"), l$config$dim, l$config$vocab_size))
      list(.ag_embedding_module(emb, seq_len))
    },
    ag_match = function(m) .ag_nn_meta_is(m, "embedding"),
    to_nn = function(cx) {
      if (!cx$first) cx$fail("is an embedding past the first module")
      cx$set_shape(cx$mod$meta$in_shape)
      E <- .ag_nn_data(cx$mod$inner$weight)                    # [dim, vocab]
      cx$add(ggml_layer_embedding(cx$st$m, ncol(E), nrow(E)), list(weight = as.vector(E)))
      cx$st$rank <- 2L
    }
  ),

  lstm = list(
    to_ag = function(cx) {
      l <- cx$l; ishape <- cx$ishape
      if (length(ishape) != 2L) cx$fail("has no c(seq_len, input_size) input shape")
      .ag_nn_check_rnn_acts(cx, "lstm")
      T_ <- ishape[1L]; inp <- ishape[2L]; U <- as.integer(l$config$units)
      rnn <- ag_lstm(inp, U)
      if (cx$has_w) {
        # Same gate order (i, f, g, o). ggml [in, 4U] / [U, 4U] -> ag [4U, in] /
        # [4U, U]; nn has one bias, ag two that add up: all of it in bias_ih.
        cell <- rnn$cell
        .ag_opt_store_weight(cell$weight_ih, t(matrix(cx$w("W_gates"), inp, 4L * U)))
        .ag_opt_store_weight(cell$weight_hh, t(matrix(cx$w("U_gates"), U, 4L * U)))
        .ag_opt_store_weight(cell$bias_ih, matrix(cx$w("b_gates"), 4L * U, 1L))
        .ag_opt_store_weight(cell$bias_hh, matrix(0, 4L * U, 1L))
      }
      list(.ag_rnn_module(rnn, inp, T_, U, isTRUE(l$config$return_sequences)))
    },
    ag_match = function(m) .ag_nn_meta_is(m, "lstm"),
    to_nn = function(cx) {
      rs <- .ag_nn_rnn_head(cx)
      cell <- cx$mod$inner$cell
      Wi <- .ag_nn_data(cell$weight_ih); Wh <- .ag_nn_data(cell$weight_hh)
      b <- as.vector(.ag_nn_data(cell$bias_ih)) + as.vector(.ag_nn_data(cell$bias_hh))
      # gate order i, f, g, o on both sides; nn_* has one bias: the sum
      cx$add(ggml_layer_lstm(cx$st$m, cell$hidden_size, return_sequences = rs),
             list(W_gates = as.vector(t(Wi)), U_gates = as.vector(t(Wh)), b_gates = b))
      cx$st$rank <- if (rs) 2L else 1L
    }
  ),

  gru = list(
    to_ag = function(cx) {
      l <- cx$l; ishape <- cx$ishape
      if (length(ishape) != 2L) cx$fail("has no c(seq_len, input_size) input shape")
      .ag_nn_check_rnn_acts(cx, "gru")
      T_ <- ishape[1L]; inp <- ishape[2L]; U <- as.integer(l$config$units)
      # nn_* resets before the recurrent product: ag_gru(reset_after = FALSE).
      rnn <- ag_gru(inp, U, reset_after = FALSE)
      if (cx$has_w) {
        # nn_*: z, r in W_zh / U_zh / b_zh, then n; h' = (1 - z) h + z n.
        # ag_*: r, z, n; h' = (1 - z) n + z h, so z_ag = 1 - z_nn = sigmoid(-a):
        # the z rows change sign. One bias in nn_*: all of it in bias_ih.
        zrn <- function(zr, nn_) {           # [2U, k] (z; r) and [U, k] -> ag rows
          rbind(zr[U + seq_len(U), , drop = FALSE], -zr[seq_len(U), , drop = FALSE], nn_)
        }
        cell <- rnn$cell
        .ag_opt_store_weight(cell$weight_ih,
          zrn(t(matrix(cx$w("W_zh"), inp, 2L * U)), t(matrix(cx$w("W_n"), inp, U))))
        .ag_opt_store_weight(cell$weight_hh,
          zrn(t(matrix(cx$w("U_zh"), U, 2L * U)), t(matrix(cx$w("U_n"), U, U))))
        .ag_opt_store_weight(cell$bias_ih,
          zrn(matrix(cx$w("b_zh"), 2L * U, 1L), matrix(cx$w("b_n"), U, 1L)))
        .ag_opt_store_weight(cell$bias_hh, matrix(0, 3L * U, 1L))
      }
      list(.ag_rnn_module(rnn, inp, T_, U, isTRUE(l$config$return_sequences)))
    },
    ag_match = function(m) .ag_nn_meta_is(m, "gru"),
    to_nn = function(cx) {
      rs <- .ag_nn_rnn_head(cx)
      cell <- cx$mod$inner$cell
      if (!identical(cell$reset_after, FALSE))
        cx$fail(paste0("is a GRU with reset_after = TRUE (the PyTorch formula); nn_* ",
                       "applies the reset before the recurrent product"))
      U <- cell$hidden_size
      Wi <- .ag_nn_data(cell$weight_ih); Wh <- .ag_nn_data(cell$weight_hh)
      b <- as.vector(.ag_nn_data(cell$bias_ih)) + as.vector(.ag_nn_data(cell$bias_hh))
      # ag rows r, z, n with z_ag = 1 - z_nn -> nn (z, r), n: z rows negated.
      # With the reset before the product b_hn sits outside r: b_n = b_in + b_hn.
      r <- seq_len(U); z <- U + r; n <- 2L * U + r
      zr <- function(M) rbind(-M[z, , drop = FALSE], M[r, , drop = FALSE])
      cx$add(ggml_layer_gru(cx$st$m, U, return_sequences = rs),
             list(W_zh = as.vector(t(zr(Wi))), U_zh = as.vector(t(zr(Wh))),
                  b_zh = c(-b[z], b[r]),
                  W_n = as.vector(t(Wi[n, , drop = FALSE])),
                  U_n = as.vector(t(Wh[n, , drop = FALSE])), b_n = b[n]))
      cx$st$rank <- if (rs) 2L else 1L
    }
  ),

  batch_norm = list(
    to_ag = function(cx) {
      l <- cx$l; ishape <- cx$ishape
      # The channel: the feature of a vector, the last axis of c(L, C), C of
      # c(H, W, C) -- statistics pooled over every position, as nn_* does.
      F <- ishape[length(ishape)]
      if (length(ishape) > 3L) cx$fail("has an input of more than 3 axes")
      bn <- ag_batch_norm(F, eps = l$config$eps %||% 1e-5,
                          momentum = l$config$momentum %||% 0.1)
      if (cx$has_w) {
        .ag_opt_store_weight(bn$gamma, matrix(cx$w("gamma"), F, 1L))
        .ag_opt_store_weight(bn$beta,  matrix(cx$w("beta"),  F, 1L))
        bn$running_mean <- matrix(cx$w("running_mean"), F, 1L)
        bn$running_var  <- matrix(cx$w("running_var"),  F, 1L)
      }
      list(if (length(ishape) == 1L) bn else .ag_channel_bn_module(bn, ishape))
    },
    ag_match = function(m) inherits(m, "ag_batch_norm") || .ag_nn_meta_is(m, "batch_norm"),
    to_nn = function(cx) {
      mod <- cx$mod
      chan <- .ag_nn_meta_is(mod, "batch_norm")
      bn <- if (chan) mod$inner else mod
      if (chan) {
        ishape <- mod$meta$in_shape
        cx$need_rank(length(ishape),
                     "normalizes per channel, but the layer before gives another rank")
        cx$set_shape(ishape)
      } else {
        cx$need_rank(1L, "normalizes a feature vector, but the layer before gives more axes")
        cx$set_shape(bn$num_features)
      }
      cx$add(ggml_layer_batch_norm(cx$st$m, eps = bn$eps, momentum = bn$momentum),
             list(gamma = as.vector(.ag_nn_data(bn$gamma)),
                  beta = as.vector(.ag_nn_data(bn$beta)),
                  running_mean = as.vector(bn$running_mean),
                  running_var = as.vector(bn$running_var)))
      if (!chan) cx$st$rank <- 1L
    }
  ),

  layer_norm = list(
    to_ag = function(cx) .ag_nn_norm_to_ag(cx, ag_layer_norm),
    ag_match = function(m) inherits(m, "ag_layer_norm"),
    to_nn = function(cx) .ag_nn_norm_to_nn(cx, ggml_layer_layer_norm)
  ),

  rms_norm = list(
    to_ag = function(cx) .ag_nn_norm_to_ag(cx, ag_rms_norm),
    ag_match = function(m) inherits(m, "ag_rms_norm"),
    to_nn = function(cx) .ag_nn_norm_to_nn(cx, ggml_layer_rms_norm)
  ),

  dropout = list(
    to_ag = function(cx) {
      dr <- ag_dropout(cx$l$config$rate)
      dr$nn_stochastic <- isTRUE(cx$l$config$stochastic)   # for the way back
      list(dr)
    },
    ag_match = function(m) inherits(m, "ag_dropout"),
    # only the rate moves (and the flag of an nn_* dropout); a plain ag dropout
    # is inverted dropout: stochastic = TRUE
    to_nn = function(cx) {
      cx$st$m <- ggml_layer_dropout(cx$st$m, cx$mod$rate,
                                    stochastic = cx$mod$nn_stochastic %||% TRUE)
    }
  ),

  # ag-only: an activation module (from ag_from_nn(): silu after a dense
  # layer, the activation of a convolution). nn_* has no activation layer, so
  # it folds into the dense / convolution before it, which must have none.
  .activation = list(
    to_ag = NULL,
    ag_match = function(m) inherits(m, "ag_activation"),
    to_nn = function(cx) {
      act <- cx$mod$activation
      n <- length(cx$st$m$layers)
      last <- if (n) cx$st$m$layers[[n]] else NULL
      if (is.null(last) || !last$type %in% c("dense", "conv_1d", "conv_2d"))
        cx$fail("follows no dense / convolution layer to fold the activation into")
      if (!is.null(last$config$activation) && !identical(last$config$activation, "linear"))
        cx$fail(sprintf("follows a layer that already has activation '%s'",
                        last$config$activation))
      if (identical(act, "softmax") && last$type != "dense")
        cx$fail("is a softmax after a convolution, which nn_* takes over another axis")
      cx$st$m$layers[[n]]$config$activation <- act
    }
  )
)

# ---- shared pieces --------------------------------------------------------

.ag_nn_pool_global <- function(m) {
  hw <- as.integer(m$in_shape[2:3])
  identical(as.integer(m$kernel_size), hw) && identical(as.integer(m$stride), hw)
}
.ag_nn_pool_shape <- function(cx) {
  cx$need_rank(3L, "takes an image, but the layer before does not give one")
  s <- cx$mod$in_shape                                # c(C, H, W)
  cx$set_shape(c(s[2L], s[3L], s[1L]))
}
.ag_nn_global_pool_to_ag <- function(cx, pool) {
  # one window over the whole image: [C*H*W, N] -> [C, N], as nn_* does
  H <- cx$ishape[1L]; W <- cx$ishape[2L]; C <- cx$ishape[3L]
  list(.ag_pool_module(pool, c(C, H, W), c(H, W), c(H, W)))
}
.ag_nn_rnn_head <- function(cx) {
  cx$need_rank(2L, "takes a sequence, but the layer before does not give one")
  cx$set_shape(cx$mod$meta$in_shape)
  isTRUE(cx$mod$meta$return_sequences)
}
.ag_nn_norm_to_ag <- function(cx, ctor) {
  F <- cx$one_d()
  nm <- ctor(F, eps = cx$l$config$eps %||% 1e-5)
  if (cx$has_w) {
    .ag_opt_store_weight(nm$gamma, matrix(cx$w("gamma"), F, 1L))
    .ag_opt_store_weight(nm$beta,  matrix(cx$w("beta"),  F, 1L))
  }
  list(nm)
}
.ag_nn_norm_to_nn <- function(cx, layer_fn) {
  mod <- cx$mod; F <- mod$normalized_shape
  cx$need_rank(1L, "normalizes a feature vector, but the layer before gives more axes")
  cx$set_shape(F)
  g  <- if (is.null(mod$gamma)) rep(1, F) else as.vector(.ag_nn_data(mod$gamma))
  be <- if (is.null(mod$beta))  rep(0, F) else as.vector(.ag_nn_data(mod$beta))
  cx$add(layer_fn(cx$st$m, eps = mod$eps), list(gamma = g, beta = be))
  cx$st$rank <- 1L
}
