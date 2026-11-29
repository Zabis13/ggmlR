# ag_from_nn() for functional models (ggml_model): the node graph as one ag_*
# module. First version: one input, one output; merges by add (any shape,
# checked at conversion) and concatenate of feature vectors. Every other node
# goes through the same translator registry as a sequential layer
# (.AG_NN_REGISTRY), so a layer type is converted by one piece of code in both
# kinds of model.
#
# forward(x) walks the nodes in topological order (nn_topo_sort(), which visits
# each node once) and keeps each node's output in a per-call list keyed by node
# id: a node with several consumers is computed once and read by all of them,
# and the tape adds up their gradients. The list lives for one call only; the
# tape keeps what backward needs. A shared layer (ggml_apply() of one layer
# object at several nodes, same layer_id) becomes ONE set of ag modules, used
# at each of its nodes, so its weights stay shared and parameters() lists them
# once.

.ag_from_nn_functional <- function(model) {
  ins <- model$inputs; outs <- model$outputs
  if (length(ins) != 1L || length(outs) != 1L)
    stop(sprintf(paste0("ag_from_nn(): the functional model has %d input(s) and %d ",
                        "output(s); only one of each is supported for now"),
                 length(ins), length(outs)), call. = FALSE)
  nodes <- nn_topo_sort(outs)
  in_id <- ins[[1L]]$id
  node_w  <- model[["node_weights"]]
  node_wd <- model[["node_weights_data"]]   # R vectors of a loaded model, read first
  has_w <- length(node_wd) > 0L ||
    (length(node_w) > 0L && any(vapply(node_w, function(w)
      any(!vapply(w, is.null, logical(1))), logical(1))))
  frozen <- model$frozen_nodes %||% list()

  shapes <- list()                      # node id -> nn (R-order) shape
  plan   <- list()                      # in topological order
  shared <- list()                      # layer_id -> list of ag modules
  owners <- list()                      # the module lists, each once
  for (node in nodes) {
    id <- node$id
    nm <- node$config$name %||% id
    what <- sprintf("node '%s' (%s, %s)", nm, id, node$node_type)
    fail <- function(why) stop("ag_from_nn(): ", what, " ", why, call. = FALSE)
    pshapes <- lapply(node$parents, function(p) shapes[[p$id]])
    shapes[[id]] <- tryCatch(nn_functional_output_shape(node, pshapes),
                             error = function(e) fail(conditionMessage(e)))
    pids <- vapply(node$parents, function(p) p$id, character(1))
    type <- node$node_type

    if (type == "input") {
      if (id != in_id) fail("is an input other than the model's")
      plan[[length(plan) + 1L]] <- list(id = id, kind = "input")
      next
    }
    if (type == "add") {
      ref <- pshapes[[1L]]
      for (k in seq_along(pshapes)[-1L])
        if (!identical(as.integer(pshapes[[k]]), as.integer(ref)))
          fail(sprintf("adds inputs of shapes c(%s) and c(%s); they must be equal",
                       paste(ref, collapse = ", "), paste(pshapes[[k]], collapse = ", ")))
      plan[[length(plan) + 1L]] <- list(id = id, kind = "add", parents = pids)
      next
    }
    if (type == "concatenate") {
      if (!all(vapply(pshapes, length, integer(1)) == 1L))
        fail(paste0("concatenates inputs with more than one axis; only feature ",
                    "vectors are supported for now"))
      plan[[length(plan) + 1L]] <- list(id = id, kind = "concat", parents = pids)
      next
    }
    if (length(pids) != 1L) fail("has several inputs, which only add / concatenate may have")

    lid <- node$layer_id
    mods <- if (!is.null(lid)) shared[[lid]] else NULL
    if (is.null(mods)) {
      entry <- .AG_NN_REGISTRY[[type]]
      if (is.null(entry) || is.null(entry$to_ag))
        fail("has no ag_* counterpart in ag_from_nn() yet")
      ishape <- as.integer(pshapes[[1L]])
      if (!length(ishape)) fail("has no known input shape")
      act <- node$config$activation
      if (identical(act, "linear")) act <- NULL
      if (!is.null(act) && !act %in% c("relu", "sigmoid", "tanh", "silu", "softmax"))
        fail(sprintf("has activation '%s', which has no ag_* counterpart", act))
      wl <- node_w[[id]]; wdl <- node_wd[[id]]
      w <- function(wn) .ag_nn_weight(wdl, wl, wn, fail)
      one_d <- function() {
        if (length(ishape) != 1L)
          fail(sprintf(paste0("takes an input of shape c(%s); only a feature ",
                              "vector is supported by ag_from_nn() for now"),
                       paste(ishape, collapse = ", ")))
        ishape
      }
      # an embedding is accepted only straight after the input (i = 1)
      cx <- list(l = list(type = type, name = nm, config = node$config),
                 i = if (identical(pids, in_id)) 1L else 2L, has_w = has_w,
                 ishape = ishape, act = act, w = w, fail = fail, one_d = one_d)
      mods <- entry$to_ag(cx)
      trainable <- if (!is.null(frozen[[id]])) isTRUE(frozen[[id]])
                   else !identical(node$trainable, FALSE)
      if (!trainable)
        for (m in mods) for (p in .layer_params(m)) p$requires_grad <- FALSE
      if (length(mods)) owners[[length(owners) + 1L]] <- list(name = nm, id = id, mods = mods)
      if (!is.null(lid)) shared[[lid]] <- mods
    }
    plan[[length(plan) + 1L]] <- list(id = id, kind = "layer", parents = pids, mods = mods)
  }
  out_id <- outs[[1L]]$id
  .ag_graph_module(plan, owners, out_id)
}

# The converted graph as one module. `training` is an active binding that
# sets every module, so ag_train() / ag_eval() -- also through an enclosing
# ag_sequential -- reach the layers inside, shared ones included.
.ag_graph_module <- function(plan, owners, out_id) {
  env <- new.env(parent = emptyenv())
  env$name   <- sprintf("graph(%d nodes)", length(plan))
  env$plan   <- plan
  env$owners <- owners
  all_mods <- unlist(lapply(owners, `[[`, "mods"), recursive = FALSE)
  state <- new.env(parent = emptyenv()); state$training <- TRUE
  makeActiveBinding("training", function(value) {
    if (missing(value)) return(state$training)
    state$training <- value
    for (m in all_mods)
      if (is.environment(m) && !is.null(m$training)) m$training <- value
  }, env)

  env$forward <- function(x) {
    vals <- list()                      # node id -> output, this call only
    for (st in plan) {
      vals[[st$id]] <- switch(st$kind,
        input  = x,
        add    = Reduce(ag_add, vals[st$parents]),
        concat = Reduce(ag_concat_rows, vals[st$parents]),
        layer  = {
          y <- vals[[st$parents]]
          for (m in st$mods) y <- m$forward(y)
          y
        })
    }
    vals[[out_id]]
  }

  # Each module list once (a shared layer is one entry), so no tensor is
  # listed twice and an optimizer steps each weight once. Names carry the node
  # id: node names can repeat (an unnamed functional layer is named after its
  # PARENT, so branches from one input share a name), ids cannot.
  env$parameters <- function() {
    params <- list()
    for (o in owners) for (k in seq_along(o$mods)) {
      lp <- .layer_params(o$mods[[k]])
      for (pn in names(lp))
        params[[paste0(o$name, ".", o$id, if (length(o$mods) > 1L) paste0("_", k),
                       "_", pn)]] <- lp[[pn]]
    }
    params
  }
  class(env) <- c("ag_graph_from_nn", "ag_layer")
  env
}
