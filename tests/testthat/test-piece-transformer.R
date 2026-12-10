# Piece transformer: layout, the pure-R forward helpers, pt_forward() on a
# small randomly initialised model, and pt_transformer_load() from a synthetic
# checkpoint (helper-pth.R). Everything runs on the CPU in plain R.

# A small model with random weights, set directly (no checkpoint).
small_pt <- function(d = 8L, heads = 2L, layers = 2L, ff = 16L, acts = 5L,
                     activation = "relu", seed = 1L) {
  set.seed(seed)
  m <- pt_transformer(pt_cube4_layout(), d_model = d, n_heads = heads,
                      n_layers = layers, ff_dim = ff, n_actions = acts,
                      activation = activation)
  rnd <- function(...) array(rnorm(prod(c(...)), sd = 0.3), c(...))
  m$value_embed <- rnd(d, 18L)
  m$proj_w <- rnd(3L * d, d)
  m$pos_embed <- rnd(d, 56L)
  m$type_embed <- rnd(d, 3L)
  m$cls_token <- rnorm(d)
  m$piece_bias <- t(m$pos_embed) + t(m$type_embed[, m$layout$types + 1L])
  m$out_w <- rnd(d, acts)
  for (i in seq_len(layers)) {
    a <- m$blocks[[i]]$attn
    for (nm in c("w_q", "w_k", "w_v", "w_o")) a[[nm]] <- rnd(d, d)
    m$blocks[[i]]$attn <- a
    m$blocks[[i]]$ff1$w <- rnd(d, ff)
    m$blocks[[i]]$ff2$w <- rnd(ff, d)
  }
  m
}

test_that("pt_cube4_layout describes 56 pieces over 96 stickers", {
  lay <- pt_cube4_layout()
  expect_equal(dim(lay$positions), c(56L, 3L))
  expect_equal(dim(lay$mask), c(56L, 3L))
  expect_equal(as.vector(table(lay$types)), c(8L, 24L, 24L))
  expect_equal(rowSums(lay$mask), c(rep(3, 8), rep(2, 24), rep(1, 24)))
  expect_equal(lay$state_size, 96L)
  # every sticker belongs to exactly one piece
  real <- lay$positions[lay$mask]
  expect_equal(sort(real), 0:95)
})

test_that("pt_transformer builds a zeroed model and prints", {
  m <- pt_transformer(pt_cube4_layout(), d_model = 8L, n_heads = 2L,
                      n_layers = 3L, ff_dim = 16L, n_actions = 5L)
  expect_s3_class(m, "pt_transformer")
  expect_length(m$blocks, 3L)
  expect_equal(dim(m$value_embed), c(8L, 18L))
  expect_equal(dim(m$proj_w), c(24L, 8L))
  expect_equal(dim(m$pos_embed), c(8L, 56L))
  expect_equal(dim(m$type_embed), c(8L, 3L))
  expect_equal(dim(m$blocks[[1]]$ff1$w), c(8L, 16L))
  expect_equal(dim(m$mask_batch(2L)), c(112L, 3L, 8L))
  expect_output(print(m), "Piece transformer")
  expect_output(print(m), "actions : 5")
})

test_that("layer norm, activations, softmax and bias helpers are exact", {
  x <- matrix(c(1, 2, 3, 4, 6, 8), 2, 3, byrow = TRUE)
  ln <- ggmlR:::.pt_layer_norm(x, g = c(1, 1, 1), b = c(0, 0, 0))
  expect_equal(rowMeans(ln), c(0, 0), tolerance = 1e-12)
  expect_equal(ln[1, ], ln[2, ], tolerance = 1e-4)   # same shape, scaled
  ln2 <- ggmlR:::.pt_layer_norm(x, g = c(2, 2, 2), b = c(1, 1, 1))
  expect_equal(ln2, 2 * ln + 1, tolerance = 1e-12)

  v <- c(-1, 0, 2)
  expect_equal(ggmlR:::.pt_act(v, "relu"), c(0, 0, 2))
  expect_equal(ggmlR:::.pt_act(v, "silu"), v / (1 + exp(-v)))
  expect_equal(ggmlR:::.pt_act(0, "gelu"), 0)
  expect_equal(ggmlR:::.pt_act(10, "gelu"), 10, tolerance = 1e-6)
  expect_error(ggmlR:::.pt_act(v, "nope"), "unknown activation")

  s <- ggmlR:::.pt_softmax_rows(matrix(c(1, 2, 3, 1000, 1000, 1000), 2, byrow = TRUE))
  expect_equal(rowSums(s), c(1, 1))
  expect_equal(s[2, ], rep(1 / 3, 3))

  expect_equal(ggmlR:::.pt_add_bias(matrix(0, 2, 3), 1:3),
               matrix(1:3, 2, 3, byrow = TRUE))
  expect_equal(ggmlR:::.pt_w(diag(2)), diag(2))
  expect_error(ggmlR:::.pt_w(diag(2), c(3, 3)), "expected 3x3")
})

test_that("pt_forward returns finite values, batch-consistent", {
  m <- small_pt()
  solved <- rep(0:5, each = 16)
  other <- rev(solved)

  q1 <- pt_forward(m, solved)
  expect_length(q1, 5L)
  expect_true(all(is.finite(q1)))

  qb <- pt_forward(m, rbind(solved, other))
  expect_equal(dim(qb), c(2L, 5L))
  expect_equal(qb[1, ], q1, tolerance = 1e-10)
  expect_equal(qb[2, ], pt_forward(m, other), tolerance = 1e-10)
  expect_false(isTRUE(all.equal(qb[1, ], qb[2, ])))

  # the mask cache is reused for the same batch width
  expect_equal(pt_forward(m, rbind(other, solved))[2, ], q1, tolerance = 1e-10)
})

test_that("pt_forward supports gelu and silu feed-forwards", {
  for (act in c("gelu", "silu")) {
    q <- pt_forward(small_pt(activation = act), rep(0:5, each = 16))
    expect_true(all(is.finite(q)), info = act)
  }
  expect_error(pt_forward(small_pt(activation = "bad"), rep(0:5, each = 16)),
               "unknown activation")
})

test_that("pt_forward validates its input", {
  m <- small_pt()
  expect_error(pt_forward(list(), rep(0L, 96)))
  expect_error(pt_forward(m, rep(0L, 95)), "expected 96")
  expect_error(pt_forward(m, rep(6L, 96)), "colours must be 0..5")
  expect_error(pt_forward(m, rep(-1L, 96)), "colours must be 0..5")
})

# ---- loading ---------------------------------------------------------------

# Torch's own shapes for a d=4, 2-head, 1-layer, ff=8, 3-action model.
pt_torch_shapes <- function(d = 4L, ff = 8L, acts = 3L) {
  list(
    local_value_embedding.weight = c(18L, d),
    piece_position_embedding.weight = c(56L, d),
    piece_type_embedding.weight = c(3L, d),
    cls_token = d,
    piece_projection.weight = c(d, 3L * d),
    piece_projection.bias = d,
    input_norm.weight = d, input_norm.bias = d,
    output_norm.weight = d, output_norm.bias = d,
    output_layer.weight = c(acts, d), output_layer.bias = acts,
    blocks.0.norm1.weight = d, blocks.0.norm1.bias = d,
    blocks.0.norm2.weight = d, blocks.0.norm2.bias = d,
    blocks.0.attn.in_proj_weight = c(3L * d, d),
    blocks.0.attn.in_proj_bias = 3L * d,
    blocks.0.attn.out_proj.weight = c(d, d),
    blocks.0.attn.out_proj.bias = d,
    blocks.0.ff.0.weight = c(ff, d), blocks.0.ff.0.bias = ff,
    blocks.0.ff.3.weight = c(d, ff), blocks.0.ff.3.bias = d)
}

make_pt_ckpt <- function(shapes, drop = NULL) {
  set.seed(7)
  shapes <- shapes[setdiff(names(shapes), drop)]
  keys <- as.character(seq_along(shapes) - 1L)
  items <- Map(function(shp, key) pk_tensor("FloatStorage", key, prod(shp),
                                            shape = shp), shapes, keys)
  stor <- Map(function(shp) f32(rnorm(prod(shp), sd = 0.3)), shapes)
  names(stor) <- keys
  make_pth(pk_dict(items), stor)
}

test_that("pt_transformer_load splits torch's fused attention weights", {
  skip_if_no_zip()
  f <- make_pt_ckpt(pt_torch_shapes())
  on.exit(unlink(f), add = TRUE)

  m <- pt_transformer_load(f, d_model = 4L, n_heads = 2L, n_layers = 1L,
                           ff_dim = 8L, n_actions = 3L)
  w <- pth_load(f)
  expect_true(m$loaded)

  inw <- w$blocks.0.attn.in_proj_weight            # [d, 3d] after reversal
  expect_equal(dim(inw), c(4L, 12L))
  a <- m$blocks[[1]]$attn
  expect_equal(a$w_q, inw[, 1:4]); expect_equal(a$w_k, inw[, 5:8])
  expect_equal(a$w_v, inw[, 9:12])
  inb <- as.vector(w$blocks.0.attn.in_proj_bias)
  expect_equal(a$b_q, inb[1:4]); expect_equal(a$b_k, inb[5:8])
  expect_equal(a$b_v, inb[9:12])

  expect_equal(m$value_embed, w$local_value_embedding.weight)
  expect_equal(m$piece_bias, t(w$piece_position_embedding.weight) +
                 t(w$piece_type_embedding.weight[, m$layout$types + 1L]))
  expect_equal(m$blocks[[1]]$ff1$w, w$blocks.0.ff.0.weight)
  expect_equal(m$out_w, w$output_layer.weight)

  q <- pt_forward(m, rep(0:5, each = 16))
  expect_length(q, 3L)
  expect_true(all(is.finite(q)))
  qb <- pt_forward(m, rbind(rep(0:5, each = 16), rep(5:0, each = 16)))
  expect_equal(qb[1, ], q, tolerance = 1e-10)
  # the cached mask is rebuilt when the batch width changes
  expect_equal(pt_forward(m, rep(0:5, each = 16)), q)
})

test_that("pt_transformer_load fails clearly on a missing or misshapen tensor", {
  skip_if_no_zip()
  f <- make_pt_ckpt(pt_torch_shapes(), drop = "cls_token")
  on.exit(unlink(f), add = TRUE)
  expect_error(pt_transformer_load(f, d_model = 4L, n_heads = 2L, n_layers = 1L,
                                   ff_dim = 8L, n_actions = 3L),
               "no tensor 'cls_token'")

  g <- make_pt_ckpt(pt_torch_shapes())
  on.exit(unlink(g), add = TRUE)
  # a checkpoint built for d_model = 4 loaded as d_model = 6
  expect_error(pt_transformer_load(g, d_model = 6L, n_heads = 2L, n_layers = 1L,
                                   ff_dim = 8L, n_actions = 3L),
               "expected")
})
