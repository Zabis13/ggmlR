# Dynamic computational graph with autograd for ggmlR
# PyTorch-style: R-level tape records operations during forward pass,
# backward() traverses tape and computes analytical gradients via closures.
#
# Hybrid approach:
#   - Training:   dynamic graph (this file) — full R control
#   - Inference:  static ggml graph (nn_build_graph / ggml_predict)
#
# Key design: ag_tensor uses environment (reference semantics) so optimizer
# updates to a tensor's value are visible to all references, just like PyTorch
# tensors. Access goes through .ag_data() / .ag_data_mut() / .ag_data_set() --
# see inst/docs/ag_data_contract.md -- not through $data, which stops being
# authoritative once a value can live on the device instead.
#
# GPU support (Phase 1):
#   - Forward pass dispatches compute-heavy ops to ggml backend.
#   - Tensors with device="gpu" still keep $data as R matrix for backward.
#   - The ggml backend is used for the actual arithmetic (matrix multiply etc.)
#     via .ag_run_op() which runs a tiny single-node graph per operation.
#   - This allows GPU acceleration while keeping backward fully in R.
#   - .ag_data(t) always returns an R matrix regardless of device.
#
# Usage:
#   w <- ag_param(matrix(runif(4*3), 4, 3))
#   x <- ag_tensor(matrix(runif(3*8), 3, 8))
#
#   with_grad_tape({
#     h    <- ag_matmul(w, x)
#     h    <- ag_relu(h)
#     loss <- ag_mse_loss(h, y)
#   })
#
#   grads <- backward(loss)
#   optimizer$step(grads)
#   optimizer$zero_grad()

# ============================================================================
# Global tape
# ============================================================================

.ag_tape <- new.env(parent = emptyenv())
.ag_tape$enabled  <- FALSE
.ag_tape$nodes    <- .ag_queue()   # tape nodes in record order: $push/$get/$len/$reset/$set

.ag_id_counter <- new.env(parent = emptyenv())
.ag_id_counter$n <- 0L

ag_next_id <- function() {
  .ag_id_counter$n <- .ag_id_counter$n + 1L
  .ag_id_counter$n
}

# ============================================================================
# ag_tensor class  (environment = reference semantics)
# ============================================================================

#' Create a dynamic tensor (no gradient tracking)
#'
#' ag_tensor is backed by an R environment so all references to the same
#' tensor see updates (like PyTorch tensors).
#'
#' @param data Numeric matrix or vector
#' @param device \code{"cpu"} (default) or \code{"gpu"}. When \code{"gpu"},
#'   compute operations will be dispatched to the ggml backend.
#' @param dtype Floating-point precision: \code{"f32"} (default), \code{"f16"},
#'   or \code{"bf16"}. Ignored on CPU; controls upload precision on GPU.
#' @return An ag_tensor object (environment)
#' @export
ag_tensor <- function(data, device = .ag_device_state$device,
                      dtype = .ag_device_state$dtype) {
  if (is.vector(data) && !is.list(data)) data <- matrix(data, ncol = 1L)
  e <- new.env(parent = emptyenv())
  e$id            <- ag_next_id()
  # Value. Read it with .ag_data(), never directly: once the tape is GPU-
  # resident this may be NULL, with the value living in a backend buffer until
  # something asks for it. Change it with .ag_data_set(), never by assignment,
  # or the device copy goes stale without saying so. Read-modify-write cycles
  # (gradcheck, optimizers, replica sync) use .ag_data_mut() + .ag_data_set().
  # Full rules: inst/docs/ag_data_contract.md.
  e$data          <- data
  e$grad          <- NULL       # filled by backward
  e$requires_grad <- FALSE
  e$grad_fn       <- NULL
  e$device        <- device
  e$dtype         <- dtype
  # Residency handles, filled in only once a tensor is kept on the device:
  #   $ptr     — backend tensor handle, valid while its context lives
  #   $shape   — [nrow, ncol] recorded at upload time, needed to read $ptr back
  #   $ctx_gen — generation the pointer was allocated under; .ag_data() refuses
  #              to read a pointer from an older generation (see .ag_data).
  #   $ctx_scope — residency pool the pointer came from, "pass" (freed at every
  #              tape reset) or "persistent" (weights and optimizer state, which
  #              outlive the step). Each pool counts generations separately, so
  #              $ctx_gen only means something alongside this.
  e$ptr           <- NULL
  e$ptr_pending   <- FALSE   # $ptr is a queued, not yet computed node (graph mode)
  e$ptr_epoch     <- NULL    # drain epoch it was queued in (.ag_handle_computed)
  e$shape         <- NULL
  e$ctx_gen       <- NULL
  e$ctx_scope     <- NULL
  #   $data_gen — generation $data was materialised from, when it is a cached
  #               download rather than the authoritative value. NULL means
  #               $data is authoritative (host-side tensor, or freshly set).
  e$data_gen      <- NULL
  class(e) <- "ag_tensor"
  # Opt-in diagnostics (GGMLR_AG_TRACE_DATA=1): replaces $data with a counting
  # active binding. Checked once here, never on the read path, so it costs
  # nothing when off. See R/ag_trace.R.
  if (.ag_trace$enabled) .ag_trace_install(e, data)
  e
}

#' Create a parameter tensor (gradient tracked)
#'
#' @param data Numeric matrix or vector
#' @param device \code{"cpu"} (default) or \code{"gpu"}
#' @param dtype Floating-point precision: \code{"f32"} (default), \code{"f16"},
#'   or \code{"bf16"}. Ignored on CPU; controls upload precision on GPU.
#' @return An ag_tensor with requires_grad = TRUE
#' @export
ag_param <- function(data, device = .ag_device_state$device,
                     dtype = .ag_device_state$dtype) {
  t <- ag_tensor(data, device = device, dtype = dtype)
  t$requires_grad <- TRUE

  # A parameter is the one tensor whose lifetime spans the entire training run,
  # so it is uploaded once into the persistent pool rather than re-sent on every
  # step. That upload was measured at 74-98% of a forward pass, and it is the
  # reason the pools were split: with_grad_tape() frees the pass pool at each
  # step, and a weight kept there would be destroyed and re-uploaded every time.
  #
  # Nothing downstream has to know. The value is still read through .ag_data(),
  # which materialises from the device on demand -- ag_save(), dp_train() and
  # the mlr3 engines go through it unchanged.
  #
  # The backend check is not optional: $device can say "gpu" before ag_device()
  # has actually initialised a backend, and .ag_r_to_gpu() errors in that case.
  # Staying on the host then is correct -- the tensor becomes resident the first
  # time it is genuinely used on the device.
  if (identical(device, "gpu") && !is.null(.ag_device_state$backend)) {
    d   <- .ag_data(t)
    ptr <- .ag_r_to_gpu(d, dtype = dtype, scope = "persistent")
    .ag_data_set_handle(t, .ag_handle(ptr, dim(d), scope = "persistent"))
    # The value now lives only in that buffer, so it has to be brought back
    # before the buffer is freed -- otherwise ag_device("cpu") would silently
    # destroy a trained weight. Registered, not copied: the rescue happens once,
    # at the reset, rather than keeping a shadow copy in step with every update.
    .ag_register_resident_value(t)
  }
  t
}

#' Check if object is an ag_tensor
#' @param x Any R object to test.
#' @return \code{TRUE} if \code{x} is an \code{ag_tensor} object, \code{FALSE} otherwise.
#' @noRd
is_ag_tensor <- function(x) inherits(x, "ag_tensor")

#' Extract the value of an ag_tensor as an R matrix
#'
#' The value of an \code{ag_tensor} lives in \code{$data} only on the CPU.  On
#' the GPU it lives in a backend buffer and \code{$data} stays \code{NULL} until
#' something materialises it, so reading \code{$data} directly works on one
#' device and returns \code{NULL} on the other.  This method downloads the value
#' when it has to and returns the same matrix either way -- use it rather than
#' \code{$data} in code that may run on a GPU.
#'
#' @param x An \code{ag_tensor}
#' @param ... Ignored
#' @return A numeric matrix holding the tensor's current value.
#' @export
#' @examples
#' t <- ag_tensor(matrix(1:6, nrow = 2))
#' as.matrix(t)
as.matrix.ag_tensor <- function(x, ...) .ag_data(x)

#' Print method for ag_tensor
#'
#' @param x An \code{ag_tensor}
#' @param ... Ignored
#' @return The input \code{x}, returned invisibly (called for its side effect of printing).
#' @export
print.ag_tensor <- function(x, ...) {
  d <- .ag_data(x)
  dtype_str <- if (!is.null(x$dtype) && x$dtype != "f32") paste0(" [", x$dtype, "]") else ""
  cat("ag_tensor [", paste(dim(d), collapse = "x"), "]",
      if (!is.null(x$device) && x$device == "gpu") " [gpu]" else "",
      dtype_str,
      if (x$requires_grad) " (requires_grad)" else "",
      "\n", sep = "")
  print(d)
  if (!is.null(x$grad)) {
    cat("  grad:\n")
    print(.ag_as_matrix(x$grad))
  }
  invisible(x)
}

# ============================================================================
# Tape recording
# ============================================================================

# `op` and `...` are the graph-backward record: the name of the rule to emit and
# whatever that rule needs (the same snapshots the closure captured). They are
# optional -- an op that does not pass them still records a perfectly good
# closure node, and a tape containing one simply does not qualify for the graph
# path (R/ag_backward_graph.R). grad_fn is always recorded either way, so the
# closure path stays the fallback for everything.
ag_record <- function(output, grad_fn, inputs, op = NULL, ...) {
  if (!.ag_tape$enabled) return(invisible(NULL))
  any_grad <- any(vapply(inputs, function(i) is_ag_tensor(i) && isTRUE(i$requires_grad), logical(1)))
  if (!any_grad) return(invisible(NULL))
  # A queue (.ag_queue, R/ag_defer.R): `c(nodes, list(node))` copied the whole
  # tape on every recorded op, O(n^2) in tape length -- ~0.6 ms/step of an LSTM
  # recording at T=512 under Rprof, growing with T.
  .ag_tape$nodes$push(c(list(
    output_id = output$id,
    grad_fn   = grad_fn,
    inputs    = inputs,
    op        = op
  ), list(...)))
  invisible(NULL)
}

#' Gradient of a tensor as an R matrix
#'
#' After \code{backward()}, \code{x$grad} holds the gradient -- as an R matrix
#' on the closure path, but as a device handle when the graph backward kept it
#' on the GPU (the default there). \code{ag_grad()} returns the value as a
#' matrix either way, so code that reads gradients does not depend on where
#' they live. In graph mode it is a synchronisation point.
#'
#' @param x An ag_tensor (usually a parameter).
#' @return A numeric matrix, or \code{NULL} when \code{x} has no gradient.
#' @export
#' @examples
#' w <- ag_param(matrix(1:4 + 0, 2, 2))
#' with_grad_tape({ loss <- ag_sum(ag_mul(w, w)) })
#' backward(loss)
#' ag_grad(w)            # 2 * w
ag_grad <- function(x) {
  if (!is_ag_tensor(x)) stop("ag_grad(): `x` must be an ag_tensor", call. = FALSE)
  g <- x$grad
  if (is.null(g)) return(NULL)
  .ag_as_matrix(g)
}

#' Run code with gradient tape enabled
#'
#' Records all ag_* operations inside \code{expr} for later \code{backward()}.
#' When the default device is \code{"gpu"}, the ggml context is reset at the
#' start of each tape.
#'
#' @section Inputs computed on the device:
#' The reset frees every intermediate result of earlier \code{ag_*} calls; only
#' \code{\link{ag_param}} weights (and tensors made from host matrices, which
#' keep a host copy) survive it. An input built from \code{ag_*} operations on
#' the GPU -- an observation normalised with \code{ag_sub}/\code{ag_mul}, say --
#' must therefore be built \emph{inside} \code{expr}: built before the tape, it
#' is destroyed on entry and the forward pass fails with "buffer was freed by a
#' tape reset".
#'
#' @param expr Expression to evaluate under gradient tape
#' @return Value of last expression in expr (invisibly)
#' @export
#' @examples
#' \donttest{
#' w <- ag_param(matrix(c(1, 0, 0, 1), 2, 2))
#' x <- ag_tensor(matrix(c(1, 2), 2, 1))
#' y <- ag_tensor(matrix(c(1, 2), 2, 1))
#' with_grad_tape({
#'   out  <- ag_matmul(w, x)
#'   loss <- ag_mse_loss(out, y)
#' })
#' backward(loss)
#' }
with_grad_tape <- function(expr) {
  .ag_tape$enabled <- TRUE
  .ag_tape$nodes$reset()

  if (.ag_device_state$device != "cpu") {
    # Pass scope only: graph nodes and activations from the previous step go,
    # resident weights and optimizer state stay. Freeing both pools here is
    # what made resident weights impossible -- a tape reset runs once per
    # training step, so anything left on the device was destroyed every step.
    .ag_reset_ggml_ctx(scope = "pass")
  }

  on.exit({
    .ag_tape$enabled <- FALSE
  })
  eval(substitute(expr), envir = parent.frame())
}

# ============================================================================
# Operations
# ============================================================================

#' Matrix multiplication
#'
#' Computes \code{A \%*\% B} and records the operation on the gradient tape.
#'
#' @param A ag_tensor or numeric matrix of shape \code{[m, k]}
#' @param B ag_tensor or numeric matrix of shape \code{[k, n]}
#' @return ag_tensor of shape \code{[m, n]}
#' @export
ag_matmul <- function(A, B) {
  device <- .ag_result_device(A, B)

  # Operands, not numbers: a resident weight stays a handle and is never
  # downloaded here. On the host path .ag_operand() is exactly .ag_data(), so
  # nothing changes for a CPU tensor.
  if (device == "gpu") {
    a_data <- .ag_operand(A)
    b_data <- .ag_operand(B)
  } else {
    a_data <- .ag_data(A)
    b_data <- .ag_data(B)
  }

  if (device == "gpu") {
    # Dispatch to ggml backend
    # ggml_mul_mat(ctx, src0, src1) = src0^T @ src1 in ggml column-major
    # For R-semantics [m,k] %*% [k,n]: pass A^T as src0 so result = A @ B
    # A: [m,k] -> A^T in ggml is [k,m] (ggml ne0=m,ne1=k -> ne0'=k,ne1'=m)
    # But ggml_mul_mat(A_ggml, B_ggml): ne0(A)==ne0(B) required
    # A_ggml has ne0=m (rows in R), B_ggml has ne0=k (rows in R) -> mismatch
    # Correct: ggml_mul_mat wants: src0[ne0,ne1] src1[ne0,ne2] -> [ne1,ne2]
    # So we need src0 to have ne0 = k (shared dim).
    # A[m,k] in R -> stored as ne0=m, ne1=k in ggml (col-major: first dim = rows)
    # For A %*% B where A[m,k], B[k,n]:
    #   We need ggml_mul_mat(B_transposed_view, A) but that gets complex.
    #   Simpler: use ggml_out_prod(A,B) = A @ B^T, or just transpose result.
    #   Easiest correct route: compute in R and wrap in ag_tensor with gpu device.
    res <- .ag_gpu_matmul(a_data, b_data)
    # A resident result becomes a tensor without touching the host; a downloaded
    # one is wrapped as before.
    out <- if (.ag_is_handle(res))
             .ag_tensor_from_handle(res, dtype = .ag_device_state$dtype)
           else
             ag_tensor(res, device = "gpu", dtype = .ag_device_state$dtype)
  } else {
    out <- ag_tensor(a_data %*% b_data)
  }

  out$requires_grad <- (is_ag_tensor(A) && A$requires_grad) ||
                       (is_ag_tensor(B) && B$requires_grad)

  if (out$requires_grad) {
    a_snap <- a_data
    b_snap <- b_data
    A_ref  <- A
    B_ref  <- B
    grad_fn <- function(grad_out) {
      # The snapshots may be handles now (a resident operand is recorded as
      # one). The closure path computes in R, so it materialises them here --
      # once, and only when this path is actually taken. The graph path reads
      # the same fields and keeps them on the device instead; see const() in
      # R/ag_backward_graph.R.
      a_m <- .ag_as_matrix(a_snap)
      b_m <- .ag_as_matrix(b_snap)
      list(
        A = if (is_ag_tensor(A_ref) && A_ref$requires_grad) grad_out %*% t(b_m) else NULL,
        B = if (is_ag_tensor(B_ref) && B_ref$requires_grad) t(a_m) %*% grad_out else NULL
      )
    }
    out$grad_fn <- grad_fn
    # a_snap/b_snap are recorded for the graph path too: it emits the same rule
    # (dA = g %*% t(B), dB = t(A) %*% g) as mul_mat nodes instead of R matmuls.
    ag_record(out, grad_fn, list(A = A, B = B),
              op = "matmul", a_snap = a_snap, b_snap = b_snap)
  }
  out
}

# Host broadcast of b over a for add / sub, as ggml_add does on the device:
# each axis of size 1 in b is repeated to a's size, both at once for [1, 1].
.ag_bcast_b <- function(a_data, b_data) {
  if (is.null(dim(b_data)) || is.null(dim(a_data))) return(b_data)
  nr <- nrow(a_data); nc <- ncol(a_data)
  if (nrow(b_data) == 1L && nr > 1L) b_data <- b_data[rep(1L, nr), , drop = FALSE]
  if (ncol(b_data) == 1L && nc > 1L) b_data <- b_data[, rep(1L, nc), drop = FALSE]
  b_data
}

# A plain number (not an ag_tensor): a length-1 numeric, with or without dim.
.ag_num_scalar <- function(v)
  !is_ag_tensor(v) && is.numeric(v) && length(v) == 1L && !is.na(v)

# On the GPU an operand must be an ag_tensor, a matrix or one number: a bare
# vector has no shape to broadcast by, and used to die in .ag_run_op's vapply.
.ag_check_no_bare_vector <- function(A, B, fn) {
  for (v in list(A, B))
    if (!is_ag_tensor(v) && is.numeric(v) && is.null(dim(v)) && length(v) > 1L)
      stop(sprintf(paste0("%s: an operand is a vector of length %d; on the GPU pass a ",
                          "matrix (e.g. [%d, 1] or [1, %d]), an ag_tensor or one number"),
                   fn, length(v), length(v), length(v)), call. = FALSE)
  invisible(NULL)
}

# s * x + b with numbers s and b, x an ag_tensor or matrix. Recorded as the
# "scale" op (dx = g * s): the shift has no gradient.
.ag_affine_scalar <- function(x, s, b) {
  s <- as.double(s); b <- as.double(b)
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  if (device == "gpu") {
    out <- .ag_wrap_result(.ag_gpu_scale_bias(.ag_operand(x), s, b), device)
  } else {
    out <- ag_tensor(.ag_data(x) * s + b, device = device)
  }
  out$requires_grad <- is_ag_tensor(x) && isTRUE(x$requires_grad)
  if (out$requires_grad) {
    grad_fn <- function(grad_out) list(x = grad_out * s)
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "scale", scalar = s)
  }
  out
}

#' Element-wise addition with broadcasting
#'
#' Computes \code{A + B}. If \code{B} is \code{[m, 1]} and \code{A} is
#' \code{[m, n]}, \code{B} is broadcast across columns (useful for bias
#' vectors). Either operand may be a plain number; on the GPU that is one
#' \code{ggml_scale_bias} node with nothing uploaded, so it can be recorded by
#' \code{\link{ag_capture}}.
#'
#' @param A ag_tensor or numeric matrix
#' @param B ag_tensor or numeric matrix (may be \code{[m,1]}, \code{[1,n]} or
#'   \code{[1,1]} for broadcasting)
#' @return ag_tensor
#' @export
ag_add <- function(A, B) {
  device <- .ag_result_device(A, B)
  if (device == "gpu") {
    # A plain number: s * x + b in one node, no [1, 1] upload.
    .ag_check_no_bare_vector(A, B, "ag_add")
    if (.ag_num_scalar(B)) return(.ag_affine_scalar(A, 1, B))
    if (.ag_num_scalar(A)) return(.ag_affine_scalar(B, 1, A))
  }

  if (device == "gpu") {
    # Operands, not numbers -- and no manual broadcast.
    #
    # The host branch below expands b into a full matrix by indexing it
    # (b_data[, 1L]), which cannot be done to a value living on the device
    # without downloading it first. That download used to break the residency
    # chain at every bias add, i.e. in essentially every network.
    #
    # It is also unnecessary: ggml_add broadcasts natively, asserting only
    # ggml_can_repeat(b, a) (src/ggml-ops-builders.c:90-95). An R matrix [m,1]
    # uploads as ne0=m, ne1=1 against the operand's ne1=n, which is exactly the
    # case that rule admits -- verified for both orientations against R.
    a_data <- .ag_operand(A)
    b_data <- .ag_operand(B)
    b_orig <- b_data
    out_sh <- c(.ag_nrow(a_data), .ag_ncol(a_data))
    out    <- .ag_wrap_result(.ag_gpu_add(a_data, b_data), device)
  } else {
    a_data <- .ag_data(A)
    b_data <- .ag_data(B)
    b_orig <- b_data

    b_data <- .ag_bcast_b(a_data, b_data)
    out    <- ag_tensor(a_data + b_data, device = device)
    out_sh <- c(nrow(a_data), ncol(a_data))
  }
  out$requires_grad <- (is_ag_tensor(A) && A$requires_grad) ||
                       (is_ag_tensor(B) && B$requires_grad)

  if (out$requires_grad) {
    A_ref <- A
    B_ref <- B
    grad_fn <- function(grad_out) {
      ga <- if (is_ag_tensor(A_ref) && A_ref$requires_grad) grad_out else NULL
      gb <- NULL
      if (is_ag_tensor(B_ref) && B_ref$requires_grad) {
        # Shapes through the accessors: b_orig may be a device handle, and
        # nrow()/ncol() on one return NULL. Only the SHAPE is needed to pick the
        # reduction, so nothing is materialised here.
        # Each broadcast axis is reduced, [1, 1] on both.
        b_dim <- .ag_dim(b_orig)
        gb <- grad_out
        if (!is.null(b_dim) && b_dim[1L] == 1L && nrow(gb) > 1L)
          gb <- matrix(colSums(gb), nrow = 1L)
        if (!is.null(b_dim) && b_dim[2L] == 1L && ncol(gb) > 1L)
          gb <- matrix(rowSums(gb), ncol = 1L)
      }
      list(A = ga, B = gb)
    }
    out$grad_fn <- grad_fn
    # b_orig plus the output shape let the graph path recognise the broadcast
    # cases; it declines those for now rather than emitting a wrong reduction.
    # The output shape is already known -- taking it from .ag_data(out) would
    # download the result just to call nrow() on it, which on the device path is
    # the whole activation crossing the bus for two integers.
    ag_record(out, grad_fn, list(A = A, B = B),
              op = "add", b_orig = b_orig,
              out_nr = out_sh[1L], out_nc = out_sh[2L])
  }
  out
}

#' Element-wise subtraction
#'
#' Computes \code{A - B}. Either operand may be a plain number, as in
#' \code{\link{ag_add}}.
#'
#' @param A ag_tensor or numeric matrix
#' @param B ag_tensor or numeric matrix
#' @return ag_tensor
#' @export
ag_sub <- function(A, B) {
  device <- .ag_result_device(A, B)
  if (device == "gpu") {
    # A plain number: s * x + b in one node, no [1, 1] upload.
    .ag_check_no_bare_vector(A, B, "ag_sub")
    if (.ag_num_scalar(B)) return(.ag_affine_scalar(A, 1, -B))
    if (.ag_num_scalar(A)) return(.ag_affine_scalar(B, -1, A))
  }

  if (device == "gpu") {
    # Operands stay on the device (a pending node in graph mode); ggml_sub
    # broadcasts b over a itself, so b goes in unexpanded.
    a_data <- .ag_operand(A)
    b_data <- .ag_operand(B)
    b_orig <- b_data
    out    <- .ag_wrap_result(.ag_gpu_sub(a_data, b_data), device)
  } else {
    a_data <- .ag_data(A)
    b_data <- .ag_data(B)
    b_orig <- b_data

    b_data <- .ag_bcast_b(a_data, b_data)
    out <- ag_tensor(a_data - b_data, device = device)
  }
  out$requires_grad <- (is_ag_tensor(A) && A$requires_grad) ||
                       (is_ag_tensor(B) && B$requires_grad)

  if (out$requires_grad) {
    A_ref <- A; B_ref <- B
    # Shapes, not values: on the device the operands are handles, and dim() of
    # one is NULL.
    a_dim <- .ag_dim(a_data); b_dim <- .ag_dim(b_orig)
    grad_fn <- function(grad_out) {
      ga <- if (is_ag_tensor(A_ref) && A_ref$requires_grad) {
        # reduce if A was broadcast-expanded (unlikely but handle symmetrically)
        g <- grad_out
        if (!is.null(a_dim) && a_dim[1L] == 1L && nrow(g) > 1L)
          g <- matrix(colSums(g), 1L)
        if (!is.null(a_dim) && a_dim[2L] == 1L && ncol(g) > 1L)
          g <- matrix(rowSums(g), ncol = 1L)
        g
      } else NULL
      gb <- if (is_ag_tensor(B_ref) && B_ref$requires_grad) {
        g <- -grad_out
        # reduce along broadcast dims
        if (!is.null(b_dim) && b_dim[1L] == 1L && nrow(g) > 1L)
          g <- matrix(colSums(g), 1L)
        if (!is.null(b_dim) && b_dim[2L] == 1L && ncol(g) > 1L)
          g <- matrix(rowSums(g), ncol = 1L)
        g
      } else NULL
      list(A = ga, B = gb)
    }
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(A = A, B = B), op = "sub",
              a_orig = a_data, b_orig = b_orig)
  }
  out
}

#' Element-wise multiplication
#'
#' @param A ag_tensor or numeric matrix
#' @param B ag_tensor or numeric matrix
#' @return ag_tensor
#' @export
ag_mul <- function(A, B) {
  device <- .ag_result_device(A, B)

  if (device == "gpu") {
    # Operands stay on the device; ggml_mul broadcasts the smaller one
    # (.ag_gpu_mul puts it second). The snapshots for the backward are the
    # same handles -- nothing is downloaded unless the closure path runs.
    a_data <- .ag_operand(A)
    b_data <- .ag_operand(B)
    a_orig <- a_data; b_orig <- b_data
    out    <- .ag_wrap_result(.ag_gpu_mul(a_data, b_data), device)
  } else {
    a_data <- .ag_data(A)
    b_data <- .ag_data(B)
    a_orig <- a_data
    b_orig <- b_data
    nr_a <- nrow(a_data); nc_a <- ncol(a_data)
    nr_b <- nrow(b_data); nc_b <- ncol(b_data)
    nr   <- max(nr_a, nr_b)
    nc   <- max(nc_a, nc_b)
    if (nr_a < nr) a_data <- a_data[rep(seq_len(nr_a), length.out = nr), , drop = FALSE]
    if (nc_a < nc) a_data <- a_data[, rep(seq_len(nc_a), length.out = nc), drop = FALSE]
    if (nr_b < nr) b_data <- b_data[rep(seq_len(nr_b), length.out = nr), , drop = FALSE]
    if (nc_b < nc) b_data <- b_data[, rep(seq_len(nc_b), length.out = nc), drop = FALSE]
    out <- ag_tensor(a_data * b_data, device = device)
  }
  out$requires_grad <- (is_ag_tensor(A) && A$requires_grad) ||
                       (is_ag_tensor(B) && B$requires_grad)

  if (out$requires_grad) {
    a_snap <- a_data; b_snap <- b_data
    A_ref  <- A;     B_ref  <- B
    a_dim  <- .ag_dim(a_orig); b_dim <- .ag_dim(b_orig)
    grad_fn <- function(grad_out) {
      nr_g <- nrow(grad_out); nc_g <- ncol(grad_out)
      .mul_grad <- function(self_dim, snap_other) {
        snap_other <- .ag_as_matrix(snap_other)      # a handle on the device path
        other_exp <- snap_other[
          rep(seq_len(nrow(snap_other)), length.out = nr_g),
          rep(seq_len(ncol(snap_other)), length.out = nc_g),
          drop = FALSE
        ]
        g <- grad_out * other_exp
        if (self_dim[1L] == 1L && nr_g > 1L)
          g <- matrix(colSums(g), 1L, nc_g)
        if (self_dim[2L] == 1L && nc_g > 1L)
          g <- matrix(rowSums(g), nrow(g), 1L)
        g
      }
      list(
        A = if (is_ag_tensor(A_ref) && A_ref$requires_grad) .mul_grad(a_dim, b_snap) else NULL,
        B = if (is_ag_tensor(B_ref) && B_ref$requires_grad) .mul_grad(b_dim, a_snap) else NULL
      )
    }
    out$grad_fn <- grad_fn
    # Graph path: dA = g * b, dB = g * a -- one ggml_mul each, with the OTHER
    # operand as the multiplier. Shapes are recorded so the emitter can refuse
    # a broadcast rather than emit a wrong reduction.
    ag_record(out, grad_fn, list(A = A, B = B), op = "mul",
              a_snap = a_snap, b_snap = b_snap,
              a_orig = a_orig, b_orig = b_orig)
  }
  out
}

#' Scale tensor by a scalar constant
#'
#' @param x ag_tensor
#' @param scalar Numeric scalar (not tracked for gradients)
#' @return ag_tensor
#' @export
ag_scale <- function(x, scalar) {
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  if (device == "gpu") {
    out <- .ag_wrap_result(.ag_gpu_scale(.ag_operand(x), scalar), device)
  } else {
    x_data <- .ag_data(x)
    out <- ag_tensor(x_data * scalar, device = device)
  }
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad
  if (out$requires_grad) {
    x_ref <- x
    grad_fn <- function(grad_out) list(x = grad_out * scalar)
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "scale", scalar = scalar)
  }
  out
}

#' @rdname ag_exp
#' @details \code{ag_relu()}: Applies the rectified linear unit: \eqn{\max(0, x)}.
#' Returns: ag_tensor
#' @export
ag_relu <- function(x) {
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  if (device == "gpu") {
    x_data <- .ag_operand(x)
    out    <- .ag_wrap_result(.ag_gpu_relu(x_data), device)
  } else {
    x_data <- .ag_data(x)
    out    <- ag_tensor(pmax(x_data, 0), device = device)
  }
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad

  if (out$requires_grad) {
    # The mask is a device node when the operand is resident. Computing it as
    # `(x_data > 0) * 1` in R would pull the activation back, which is the
    # download this stage removes -- and it is recorded on the tape, so the
    # backward graph then re-uploads the same values.
    mask  <- if (.ag_is_handle(x_data)) .ag_gpu_step(x_data) else (x_data > 0) * 1.0
    x_ref <- x
    grad_fn <- function(grad_out) list(x = grad_out * .ag_as_matrix(mask))
    out$grad_fn <- grad_fn
    # Same multiplier the closure uses, recorded so the graph path can emit
    # dx = g * mask as a single ggml_mul node.
    ag_record(out, grad_fn, list(x = x), op = "elemwise_mul", mult = mask)
  }
  out
}

#' @rdname ag_exp
#' @details \code{ag_sigmoid()}: Applies \eqn{1 / (1 + e^{-x})}.
#' Returns: ag_tensor
#' @export
ag_sigmoid <- function(x) {
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  if (device == "gpu") {
    s <- .ag_gpu_sigmoid(.ag_operand(x))
  } else {
    s <- 1.0 / (1.0 + exp(-.ag_data(x)))
  }
  out <- .ag_wrap_result(s, device)
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad

  if (out$requires_grad) {
    s_snap <- s
    # s * (1 - s) as device nodes when s is resident: computing it in R would
    # pull the activation back and then hand the backward graph a host matrix
    # to upload again.
    mult <- if (.ag_is_handle(s)) .ag_gpu_sigmoid_grad(s)
            else s_snap * (1.0 - s_snap)
    grad_fn <- function(grad_out) list(x = grad_out * .ag_as_matrix(mult))
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "elemwise_mul", mult = mult)
  }
  out
}

#' @rdname ag_exp
#' @details \code{ag_silu()}: Applies \eqn{x / (1 + e^{-x})}, the activation of the feed-forward half of
#' \code{\link{ggml_layer_transformer_block}}. One node on the tape (forward
#' \code{ggml_silu}, backward \code{ggml_silu_back}) rather than the three of
#' \code{ag_mul(x, ag_sigmoid(x))}, and it runs in the graph backward, so it can
#' be part of an \code{\link{ag_capture_step}} recording.
#' Returns: ag_tensor of the same shape as \code{x}
#' @examples
#' ag_silu(ag_tensor(matrix(c(-2, 0, 2), 3, 1)))
#' @export
ag_silu <- function(x) {
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  if (device == "gpu") {
    x_data <- .ag_operand(x)
    out    <- .ag_wrap_result(.ag_gpu_silu(x_data), device)
  } else {
    x_data <- .ag_data(x)
    out    <- ag_tensor(x_data / (1.0 + exp(-x_data)), device = device)
  }
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad
  if (out$requires_grad) {
    # d silu(x) = s * (1 + x * (1 - s)), s = sigmoid(x). The snapshot is x, as
    # ggml_silu_back wants it; a resident x stays a handle.
    x_snap <- x_data
    grad_fn <- function(grad_out) {
      xm <- .ag_as_matrix(x_snap)
      s  <- 1.0 / (1.0 + exp(-xm))
      list(x = grad_out * s * (1.0 + xm * (1.0 - s)))
    }
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "silu", x_snap = x_snap)
  }
  out
}

#' @rdname ag_exp
#' @details \code{ag_tanh()}: 
#' Returns: ag_tensor
#' @export
ag_tanh <- function(x) {
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  if (device == "gpu") {
    t_val <- .ag_gpu_tanh(.ag_operand(x))
  } else {
    t_val <- tanh(.ag_data(x))
  }
  out <- .ag_wrap_result(t_val, device)
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad

  if (out$requires_grad) {
    t_snap <- t_val
    # 1 - t^2 on the device when t is resident -- see ag_sigmoid above.
    mult <- if (.ag_is_handle(t_val)) .ag_gpu_tanh_grad(t_val)
            else 1.0 - t_snap^2
    grad_fn <- function(grad_out) list(x = grad_out * .ag_as_matrix(mult))
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "elemwise_mul", mult = mult)
  }
  out
}

#' Softmax activation (column-wise)
#'
#' Applies numerically stable softmax along rows so that each column (one
#' sample) sums to 1.
#'
#' @param x ag_tensor of shape \code{[classes, batch_size]}
#' @return ag_tensor of the same shape as \code{x}
#' @export
ag_softmax <- function(x) {
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  if (device == "gpu") {
    # Unlike the other activations, softmax records no precomputed multiplier:
    # its rule needs p itself, and the backward graph builds the whole
    # p * (g - colSums(p * g)) from it. So keeping p resident is the entire
    # change -- const() already accepts a handle.
    p <- .ag_gpu_softmax(.ag_operand(x))
  } else {
    x_data <- .ag_data(x)
    # Numerically stable softmax (column-wise)
    mx <- apply(x_data, 2, max)
    mx <- matrix(mx, nrow = nrow(x_data), ncol = ncol(x_data), byrow = TRUE)
    e  <- exp(x_data - mx)
    s  <- matrix(colSums(e), nrow = nrow(x_data), ncol = ncol(x_data), byrow = TRUE)
    p  <- e / s
  }

  out <- .ag_wrap_result(p, device)
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad

  if (out$requires_grad) {
    p_snap <- p
    grad_fn <- function(grad_out) {
      # The closure path computes in R; a resident p is materialised once here,
      # and only if this path runs at all.
      pm    <- .ag_as_matrix(p_snap)
      dot   <- colSums(pm * grad_out)
      dot_m <- matrix(dot, nrow = nrow(pm), ncol = ncol(pm), byrow = TRUE)
      list(x = pm * (grad_out - dot_m))
    }
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "softmax", p_snap = p_snap)
  }
  out
}

# ============================================================================
# Loss functions
# ============================================================================

#' Mean Squared Error loss
#'
#' @param pred ag_tensor [units, batch_size]
#' @param target ag_tensor or matrix [units, batch_size]
#' @return scalar ag_tensor
#' @export
ag_mse_loss <- function(pred, target) {
  device <- if (is_ag_tensor(pred)) pred$device else "cpu"

  if (device == "gpu") {
    # The difference is what backward needs, and it is the size of the whole
    # activation -- so it is computed and kept on the device. Downloading pred
    # here (which .ag_data would do) would strand every resident tensor
    # upstream: the loss sits at the end of the forward chain.
    p_data <- .ag_operand(pred)
    t_data <- .ag_operand(target)
    n      <- .ag_nrow(p_data) * .ag_ncol(p_data)
    parts  <- .ag_gpu_mse_parts(p_data, t_data, n)
    diff   <- parts$diff
    # The loss is a device handle now, not a 1x1 matrix. Wrapping it keeps the
    # scalar on the GPU: reading it is a download the caller asks for, rather
    # than one every step pays whether or not anyone looks.
    out    <- if (.ag_is_handle(parts$loss))
                .ag_tensor_from_handle(parts$loss, dtype = .ag_device_state$dtype)
              else
                ag_tensor(parts$loss, device = device)
  } else {
    p_data <- .ag_data(pred)
    t_data <- .ag_data(target)
    diff   <- p_data - t_data
    n      <- length(diff)
    out    <- ag_tensor(matrix(sum(diff^2) / n), device = device)
  }
  out$requires_grad <- is_ag_tensor(pred) && pred$requires_grad

  if (out$requires_grad) {
    diff_snap <- diff
    pred_ref  <- pred
    grad_fn <- function(grad_out) {
      # The closure path computes in R, so a resident diff is materialised here
      # -- once, and only if this path runs. The graph path takes the same
      # snapshot as a handle and never brings it back (see const()).
      list(pred = (2.0 / n) * .ag_as_matrix(diff_snap) * as.numeric(grad_out))
    }
    out$grad_fn <- grad_fn
    # Graph path: gradient is a ready matrix times a scalar (see loss_const).
    ag_record(out, grad_fn, list(pred = pred),
              op = "loss_const", gmat = diff_snap, gscale = 2.0 / n)
  }
  out
}

#' Categorical Cross-Entropy loss
#'
#' Generic CE: \code{-sum(target * log(pred)) / batch_size}.
#' The gradient w.r.t. \code{pred} is \code{-target / pred / n}.
#' Use \code{ag_softmax_cross_entropy_loss()} for the numerically stable
#' combined softmax + CE (fused gradient \code{(p - y) / n}).
#'
#' @param pred ag_tensor [classes, batch_size]  probabilities (any, not just softmax)
#' @param target matrix [classes, batch_size]   one-hot (or soft) labels
#' @return scalar ag_tensor
#' @export
ag_cross_entropy_loss <- function(pred, target) {
  p_data <- .ag_data(pred)
  t_data <- .ag_data(target)
  device <- if (is_ag_tensor(pred)) pred$device else "cpu"

  eps     <- 1e-7
  p_clamp <- pmax(pmin(p_data, 1 - eps), eps)
  n       <- ncol(p_data)
  out     <- ag_tensor(matrix(-sum(t_data * log(p_clamp)) / n), device = device)
  out$requires_grad <- is_ag_tensor(pred) && pred$requires_grad

  if (out$requires_grad) {
    p_snap <- p_clamp
    t_snap <- t_data
    grad_fn <- function(grad_out) {
      list(pred = (-t_snap / p_snap) / n * as.numeric(grad_out))
    }
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(pred = pred),
              op = "loss_const", gmat = -t_snap / p_snap, gscale = 1.0 / n)
  }
  out
}

#' Fused softmax + cross-entropy loss (numerically stable)
#'
#' Combines softmax and CE in one op using the fused gradient \code{(p - y) / n}.
#' More numerically stable than chaining \code{ag_softmax} + \code{ag_cross_entropy_loss}.
#' Use this when your last layer outputs raw logits.
#'
#' @param logits ag_tensor [classes, batch_size]  raw (pre-softmax) scores
#' @param target matrix [classes, batch_size]     one-hot labels
#' @return scalar ag_tensor
#' @export
ag_softmax_cross_entropy_loss <- function(logits, target) {
  l_data <- .ag_data(logits)
  t_data <- .ag_data(target)
  device <- if (is_ag_tensor(logits)) logits$device else "cpu"

  # Auto-convert 0-based integer indices to one-hot matrix [classes, seq_len].
  # Accepts: integer vector, numeric vector without dim, or integer matrix [1, seq_len].
  if (is.integer(t_data) ||
      (is.numeric(t_data) && is.null(dim(t_data))) ||
      (!is.null(dim(t_data)) && nrow(t_data) == 1L && nrow(l_data) > 1L)) {
    idx    <- as.integer(t_data)          # 0-based indices, length = seq_len
    n_cls  <- nrow(l_data)
    n_seq  <- ncol(l_data)
    oh     <- matrix(0.0, n_cls, n_seq)
    for (i in seq_along(idx)) oh[idx[i] + 1L, i] <- 1.0
    t_data <- oh
  }

  # Numerically stable softmax
  mx     <- apply(l_data, 2, max)
  mx_m   <- matrix(mx, nrow(l_data), ncol(l_data), byrow = TRUE)
  e      <- exp(l_data - mx_m)
  s      <- matrix(colSums(e), nrow(l_data), ncol(l_data), byrow = TRUE)
  p      <- e / s

  eps    <- 1e-7
  p_c    <- pmax(p, eps)
  n      <- ncol(l_data)
  out    <- ag_tensor(matrix(-sum(t_data * log(p_c)) / n), device = device)
  out$requires_grad <- is_ag_tensor(logits) && logits$requires_grad

  if (out$requires_grad) {
    p_snap <- p
    t_snap <- t_data
    grad_fn <- function(grad_out) {
      list(logits = (p_snap - t_snap) / n * as.numeric(grad_out))
    }
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(logits = logits),
              op = "loss_const", gmat = p_snap - t_snap, gscale = 1.0 / n)
  }
  out
}

# ============================================================================
# Backward pass
# ============================================================================

#' Run backward pass from a scalar loss tensor
#'
#' Traverses the gradient tape in reverse and accumulates gradients into
#' \code{tensor$grad} for all leaf tensors with \code{requires_grad = TRUE}.
#'
#' @param loss Scalar ag_tensor
#' @return Named environment: tensor id -> gradient matrix (for use by optimizer$step)
#' @export
#' @examples
#' \donttest{
#' w <- ag_param(matrix(runif(4), 2, 2))
#' x <- ag_tensor(matrix(c(1, 2), 2, 1))
#' y <- ag_tensor(matrix(c(0, 1), 2, 1))
#' with_grad_tape({
#'   out  <- ag_matmul(w, x)
#'   loss <- ag_mse_loss(out, y)
#' })
#' grads <- backward(loss)
#' }
backward <- function(loss) {
  if (!is_ag_tensor(loss)) stop("backward() requires an ag_tensor")

  # ⚠️ NOT an unconditional barrier -- that is what makes fusion possible.
  #
  # This used to drain here, on the reasoning that both backward paths need the
  # forward's values to exist. That is true of the CLOSURE path, which reads
  # snapshots as R matrices, and false of the graph path, which only ever takes
  # their pointers (const() in R/ag_backward_graph.R). Draining for both cost
  # the graph path the one thing it needed to fuse: an uncomputed forward it
  # could append to.
  #
  # So the drain moves to where the values are actually required. The graph
  # path, when it fuses, queues its gradient roots and lets the barrier fire at
  # the optimizer; when it does not fuse, it computes as before. The closure
  # path drains below, right before it starts reading matrices.
  #
  # Costs nothing when the queue is empty, which is every non-deferred run.

  # Graph path: the whole backward pass as one ggml graph, when enabled and when
  # every node on the tape is an op it can emit. Measured at 2-3.6x the closure
  # path; see R/ag_backward_graph.R for why it must stay all-or-nothing.
  #
  # It returns NULL for any tape it will not take, and any error in it is a
  # fallback rather than a failure: the closure path below computes the same
  # gradients and is always available.
  if (.ag_bwd_is_enabled()) {
    prof_t0 <- if (isTRUE(.ag_bwd$prof)) Sys.time() else NULL
    graph_grads <- tryCatch(
      .ag_bwd_run_graph(loss, .ag_tape$nodes$get()),
      error = function(e) {
        # An ERROR in the graph path is not a refusal: it is a bug the closures
        # would hide (a test passed for months that way). Strict mode -- for
        # tests and debugging -- turns it into an error instead.
        if (.ag_bwd_strict())
          stop("ggmlR: the graph backward failed (strict mode, no fallback): ",
               conditionMessage(e), call. = FALSE)
        .ag_bwd$last_path <- paste0("closures (error: ", conditionMessage(e), ")")
        NULL
      })
    if (is.null(graph_grads)) .ag_bwd_note_fallback(.ag_bwd$last_path)
    if (!is.null(graph_grads)) {
      if (!is.null(prof_t0)) { tw <- Sys.time() }
      .ag_bwd_write_leaf_grads(graph_grads)
      if (!is.null(prof_t0)) {
        # Two stages the in-graph clock cannot see: installing $grad on the leaf
        # tensors, and whatever backward() itself spends around the call
        # (tryCatch, the tape scan and .ag_ctx_ensure that run before the
        # in-graph clock starts). The first real-model profile accounted for
        # only ~80%% of backward() on the large models, and this is the rest.
        #
        # The first stage is named for what it COSTS, not for the function it
        # calls. .ag_bwd_write_leaf_grads is 0.05-0.11 ms of R arithmetic on the
        # CPU path but 4-5 ms here, because the values it installs still have to
        # be materialised off the device. Calling the stage "write_leaf" invited
        # exactly one wrong conclusion -- that a third of the backward was R-side
        # bookkeeping to be optimised away, when it is transfer that residency
        # would remove. Keep the name pointing at the cost.
        .ag_bwd_prof_extra("leaf_fetch", tw)
        .ag_bwd_prof_extra("bwd_other",  prof_t0, subtract = TRUE)
      }
      return(invisible(graph_grads))
    }
  } else {
    .ag_bwd$last_path <- "closures"
  }

  # The closure path's barrier. Everything below computes in R from snapshots
  # (.ag_as_matrix inside each grad_fn), so the forward's values have to exist
  # by here -- unlike the graph path above, which needs only their pointers.
  #
  # Reached either because the graph path is off, or because it refused this
  # tape. Both are exactly the cases where a queued forward must be settled.
  .ag_defer_drain()

  grads <- new.env(hash = TRUE, parent = emptyenv())
  assign(as.character(loss$id), matrix(1.0), envir = grads)

  nodes <- rev(.ag_tape$nodes$get())

  for (node in nodes) {
    grad_out <- get0(as.character(node$output_id), envir = grads)
    if (is.null(grad_out)) next

    input_grads <- node$grad_fn(grad_out)

    for (nm in names(node$inputs)) {
      inp <- node$inputs[[nm]]
      if (!is_ag_tensor(inp) || !isTRUE(inp$requires_grad)) next
      ig  <- input_grads[[nm]]
      if (is.null(ig)) next

      key      <- as.character(inp$id)
      existing <- get0(key, envir = grads)
      if (is.null(existing)) {
        assign(key, ig, envir = grads)
      } else {
        assign(key, existing + ig, envir = grads)
      }
    }
  }

  .ag_bwd_write_leaf_grads(grads)

  invisible(grads)
}

# Write accumulated gradients back to the leaf tensors' $grad fields.
#
# Shared by both backward paths so they cannot drift: whatever the graph path
# computes lands in $grad exactly the way the closure path's results do.
.ag_bwd_write_leaf_grads <- function(grads) {
  # Each tensor is written ONCE, however many tape nodes consume it.
  #
  # `grads` already holds the total: the backward walk above accumulates every
  # path into grads[[id]] before this runs. Adding it per referencing node --
  # which is what this loop did until it was caught by a slice/concat test --
  # multiplies the gradient by the number of consumers: a tensor sliced into 4
  # attention heads came out 4x too large. The forward pass is unaffected, and
  # a doubled gradient still trains (just with an inflated learning rate), so
  # nothing about it is visible without differentiating against a reference.
  seen <- new.env(hash = TRUE, parent = emptyenv())
  for (node in .ag_tape$nodes$get()) {
    for (inp in node$inputs) {
      if (!is_ag_tensor(inp) || !isTRUE(inp$requires_grad)) next
      key <- as.character(inp$id)
      if (!is.null(get0(key, envir = seen))) next
      assign(key, TRUE, envir = seen)
      g <- get0(key, envir = grads)
      if (!is.null(g)) {
        # An EXISTING gradient is materialised before it is added to.
        #
        # Not merely because `+` cannot take a handle: a gradient that survives
        # into a second backward() has outlived its buffer. with_grad_tape()
        # calls .ag_reset_ggml_ctx(), which frees the contexts and bumps
        # ctx_gen, so a handle installed on the previous pass points at
        # released memory by the time the next pass writes to it. Caught by the
        # accumulation test: "buffer freed by a tape reset (generation 12 < 13)".
        #
        # So residency for $grad lasts exactly as long as the tape that
        # produced it. That is enough for the case it was built for -- the
        # optimizer reads $grad within the same step -- and anything that holds
        # a gradient across a tape boundary gets a plain matrix, which is what
        # it needs anyway.
        if (is.null(inp$grad)) {
          inp$grad <- g
          # A handle here lives in a buffer the next with_grad_tape() frees.
          # Register the tensor so the reset materialises it first -- a
          # gradient is the one piece of state with no host fallback, so
          # letting the pointer die would lose it outright.
          if (.ag_is_handle(g)) .ag_register_pending_grad(inp)
        } else {
          # Reading the existing gradient must stay strict. A dead handle here
          # means someone accumulated across a tape boundary without clearing
          # first, and that is a defect at the call site -- dp_train had one,
          # fixed by zeroing each replica's gradients before its pass. Swallowing
          # the error would turn a lost gradient into silently worse training.
          prev <- .ag_as_matrix(inp$grad)
          inp$grad <- prev + .ag_as_matrix(g)
        }
      }
    }
  }
  invisible(NULL)
}

# ============================================================================
# Optimizers
# ============================================================================

# Where does an optimizer step get its gradients?
#
# Two places hold a gradient and they do not hold the same thing:
#
#   p$grad                  accumulates across backward() calls
#   backward()'s return env holds only the last call's gradients
#
# step(grads) reads the env, which is right for the ordinary one-batch loop and
# wrong the moment micro-batches are accumulated -- it would apply the last one
# and drop the rest. step() with no argument reads $grad instead, so it sees
# the accumulated sum. Both spellings stay supported: dp_train() and the mlr3
# learners pass an env of their own (averaged across replicas, in dp_train's
# case) and must keep working unchanged.
#
# `n` divides the result when the optimizer is averaging accumulated steps.
#
# `as_matrix = FALSE` keeps a resident gradient on the device, for a caller that
# can consume a handle -- the device Adam step. The default stays TRUE, so the
# host path and SGD are unchanged: they need the numbers, and this is the single
# download a whole backward pass pays, instead of one per leaf.
.ag_opt_grad_for <- function(p, grads, n = 1L, as_matrix = TRUE) {
  g <- if (is.null(grads)) p$grad else get0(as.character(p$id), envir = grads)
  if (is.null(g)) return(NULL)

  if (!as_matrix && .ag_is_handle(g)) {
    # Averaging accumulated micro-batches happens on the device too; dividing on
    # the host would mean downloading the very gradient this branch is keeping.
    if (n > 1L)
      return(.ag_run_op(function(ctx, ptrs) ggml_scale(ctx, ptrs[[1L]], 1 / n),
                        inputs = list(g), out_shape = .ag_dim(g),
                        resident = TRUE))
    return(g)
  }

  g <- .ag_as_matrix(g)
  if (n > 1L) g / n else g
}

# Wrap whatever a GPU helper returned into an ag_tensor.
#
# The helpers now return either a matrix (as always) or a device handle (when
# their operands were resident and the result was kept there). This picks the
# right constructor, so an operation does not have to branch on it.
.ag_wrap_result <- function(res, device, dtype = .ag_device_state$dtype) {
  if (.ag_is_handle(res)) .ag_tensor_from_handle(res, dtype = dtype)
  else ag_tensor(res, device = device, dtype = dtype)
}

# A zero tensor shaped like a parameter, on the device when the optimizer runs
# there and as an R matrix when it does not.
#
# Moments are created once per optimizer and updated in place afterwards, so the
# resident form is allocated in the persistent pool -- the pass pool is freed at
# every tape reset, which for an optimizer moment would mean losing the running
# average once per training step.
.ag_opt_zero_like <- function(p, resident) {
  d <- .ag_data(p)
  z <- matrix(0.0, nrow(d), ncol(d))
  if (!isTRUE(resident)) return(z)
  # F32 whatever ag_dtype() is: Adam's moments underflow in f16 (see .ag_master_of).
  ptr <- .ag_r_to_gpu(z, dtype = "f32", scope = "persistent")
  .ag_handle(ptr, dim(z), scope = "persistent")
}

# Install an updated weight, keeping device residency when the parameter has it.
#
# Both optimizers compute the new value as an R matrix and then have to store
# it. .ag_data_set() would be the obvious call, but it drops $ptr by design, so
# a resident weight would fall back to the host on its first update and be
# re-uploaded every step afterwards -- exactly the cost ag_param() now avoids.
# When the parameter is resident the value goes into the buffer it already owns
# instead; when it is not, this is plain .ag_data_set().
.ag_opt_store_weight <- function(p, value) {
  # Graph mode: a queued node may still READ this weight (a forward nobody has
  # read yet). Writing first would make it compute with the new value. Writing
  # a parameter is therefore a synchronisation point (see ag_graph_mode).
  if (.ag_defer_len()) .ag_defer_drain()
  if (!is.null(p$ptr) && .ag_ptr_is_live(p))
    .ag_data_write_resident(p, value)
  else
    .ag_data_set(p, value)
}

# Accumulation bookkeeping shared by both optimizers: count a completed
# backward() and say whether this call should actually update the weights.
# Returns the divisor to apply, or NULL when the step is still being filled.
.ag_opt_accum_tick <- function(env) {
  if (env$accumulate_steps <= 1L) return(1L)
  env$accum_count <- env$accum_count + 1L
  if (env$accum_count < env$accumulate_steps) return(NULL)
  env$accum_count <- 0L
  if (isTRUE(env$average)) env$accumulate_steps else 1L
}

# ---------------------------------------------------------------------------
# Optimizer state: opt$state() / opt$load_state(), shared by Adam and SGD.
#
# Keyed by POSITION in the (deduplicated) parameter list, like the step itself;
# names, when both sides have them, are a check on top. Slot matrices are R
# doubles on the host whatever the device: resident moments are downloaded, and
# an f32 value is exact in a double. Hyperparameters are recorded for
# diagnostics and NOT restored (the constructor / a scheduler owns them); t and
# accum_count ARE restored -- Adam's bias correction depends on t.
# ---------------------------------------------------------------------------

AG_OPT_STATE_FORMAT  <- "ggmlR.ag_opt_state"
AG_OPT_STATE_VERSION <- 1L

# `master = TRUE` (Adam) also records the F32 master of every resident weight
# that is not F32 (.ag_master_of), NULL for the others. It is an optional field,
# not a slot: states without it (older ones, SGD) load as before.
.ag_opt_state <- function(env, type, slot_names, hyper, master = FALSE) {
  if (env$accum_count > 0L)
    warning("optimizer state(): taken mid-accumulation (", env$accum_count, " of ",
            env$accumulate_steps, " backward passes); the accumulated gradients ",
            "live in the parameters' $grad and are not part of the state",
            call. = FALSE)
  grab <- function(x) {
    if (!.ag_is_handle(x)) return(x)
    if (!.ag_handle_live(x))
      stop("optimizer state(): a moment lives in a freed device buffer ",
           "(the device was released since the last step)", call. = FALSE)
    .ag_as_matrix(x)
  }
  list(format      = AG_OPT_STATE_FORMAT,
       version     = AG_OPT_STATE_VERSION,
       type        = type,
       t           = env$t %||% 0L,
       accum_count = env$accum_count,
       names       = names(env$params),
       slots       = stats::setNames(lapply(slot_names, function(s) lapply(env[[s]], grab)),
                                     slot_names),
       master      = if (isTRUE(master)) lapply(env$params, function(p) {
                       mh <- .ag_master_separate(p)
                       if (is.null(mh)) NULL else .ag_as_matrix(mh)
                     }),
       hyper       = hyper)
}

.ag_opt_load_state <- function(env, state, type, slot_names, hyper) {
  fail <- function(...) stop("optimizer load_state(): ", ..., call. = FALSE)
  if (!is.list(state) || !identical(state$format, AG_OPT_STATE_FORMAT))
    fail("not an optimizer state (from opt$state())")
  if (!identical(state$version, AG_OPT_STATE_VERSION))
    fail("unsupported state version ", format(state$version),
         " (this ggmlR reads version ", AG_OPT_STATE_VERSION, ")")
  if (!identical(state$type, type))
    fail("state is for a '", format(state$type), "' optimizer, this one is '", type, "'")

  n <- length(env$params)
  for (s in slot_names) {
    if (length(state$slots[[s]]) != n)
      fail("state has ", length(state$slots[[s]]), " parameters, optimizer has ", n)
  }
  nm_env <- names(env$params); nm_st <- state$names
  if (!is.null(nm_env) && !is.null(nm_st) && !identical(nm_env, nm_st))
    fail("parameter names differ from the state's (position is the key, names ",
         "are the check)\n  optimizer: ", paste(nm_env, collapse = ", "),
         "\n  state:     ", paste(nm_st, collapse = ", "))
  for (i in seq_len(n)) {
    d <- as.integer(.ag_sel_dim(env$params[[i]]))
    for (s in slot_names) {
      v <- state$slots[[s]][[i]]
      if (!is.numeric(v) || !identical(as.integer(dim(v)), d))
        fail("slot '", s, "' of parameter ", i, " has shape ",
             paste(dim(v) %||% length(v), collapse = "x"), ", expected ",
             paste(d, collapse = "x"))
      if (!all(is.finite(v))) fail("slot '", s, "' of parameter ", i, " is not finite")
    }
  }
  if (!is.null(state$master)) {
    if (!is.list(state$master) || length(state$master) != n)
      fail("state has master weights for ", length(state$master),
           " parameters, optimizer has ", n)
    for (i in seq_len(n)) {
      v <- state$master[[i]]
      if (is.null(v)) next
      d <- as.integer(.ag_sel_dim(env$params[[i]]))
      if (!is.numeric(v) || !identical(as.integer(dim(v)), d))
        fail("master weight of parameter ", i, " has shape ",
             paste(dim(v) %||% length(v), collapse = "x"), ", expected ",
             paste(d, collapse = "x"))
      if (!all(is.finite(v))) fail("master weight of parameter ", i, " is not finite")
    }
  }
  int_ok <- function(x) is.numeric(x) && length(x) == 1L && !is.na(x) && x >= 0 && x == round(x)
  if (!int_ok(state$t) || !int_ok(state$accum_count)) fail("t / accum_count are not counts")

  differ <- Filter(function(h) !isTRUE(all.equal(state$hyper[[h]], hyper[[h]])), names(hyper))
  if (length(differ)) {
    # A classed condition so callers that report hyperparameter changes on their
    # own level can drop exactly this one (withCallingHandlers on the class);
    # it is still an ordinary warning for everyone else. $changed carries the
    # data: name, current value, value in the state.
    changed <- lapply(stats::setNames(differ, differ), function(h)
      list(current = hyper[[h]], state = state$hyper[[h]]))
    msg <- paste0("optimizer load_state(): hyperparameters differ from the state's ",
                  "and are NOT restored: ",
                  paste(sprintf("%s = %s (state %s)", differ,
                                vapply(differ, function(h) format(hyper[[h]]), ""),
                                vapply(differ, function(h) format(state$hyper[[h]]), "")),
                        collapse = ", "))
    warning(structure(class = c("ggmlR_opt_hyper_warning", "warning", "condition"),
                      list(message = msg, call = NULL, changed = changed)))
  }

  # All checks passed -- now write. A live device moment is overwritten in its
  # own persistent buffer; otherwise the slot becomes a host matrix.
  for (s in slot_names) {
    for (i in seq_len(n)) {
      v   <- state$slots[[s]][[i]]
      cur <- env[[s]][[i]]
      if (.ag_is_handle(cur) && .ag_handle_live(cur)) {
        .ag_xfer_up(cur$ptr, as.numeric(v), "opt load_state")
      } else {
        env[[s]][[i]] <- matrix(as.numeric(v), nrow(v), ncol(v))
      }
    }
  }
  # Master weights become the parameter values. On a resident weight that is
  # not F32 the master is created first, so the write below reaches it
  # unrounded (.ag_data_write_resident writes through) while the working
  # weight gets the rounded value; anywhere else the value is installed as is.
  if (!is.null(state$master)) {
    for (i in seq_len(n)) {
      v <- state$master[[i]]
      if (is.null(v)) next
      p <- env$params[[i]]
      .ag_master_of(p)
      .ag_opt_store_weight(p, matrix(as.numeric(v), nrow(v), ncol(v)))
    }
  }
  if (!is.null(env$t)) env$t <- as.integer(state$t)
  env$accum_count <- as.integer(state$accum_count)
  invisible(TRUE)
}

# Optimizers walk params by POSITION, never by name: an unnamed list has no
# names to loop over (nothing was ever updated) and a duplicated name resolves
# to its first match (that parameter stepped twice, the other never). Position
# is unambiguous; the names are kept only for display and opt$m$<name>.
#
# The one thing position cannot fix is the same tensor listed twice -- it would
# take two steps per call. Dropped here, once, with a warning.
.ag_opt_unique_params <- function(params) {
  ids <- vapply(params, function(p)
    if (is_ag_tensor(p)) as.character(p$id) else NA_character_, character(1))
  dup <- duplicated(ids) & !is.na(ids)
  if (any(dup)) {
    warning(sprintf("optimizer: %d parameter(s) listed more than once (same tensor); ",
                    sum(dup)), "keeping the first occurrence of each.", call. = FALSE)
    params <- params[!dup]
  }
  params
}

#' @rdname optimizer_adam
#' @details \code{optimizer_sgd()}: 
#' Returns: An optimizer environment with \code{step(grads)}, \code{zero_grad()}, \code{state()} and \code{load_state(state)}. \code{state()} returns a versioned list (moments as host double matrices, \code{t}, \code{accum_count}); \code{load_state()} checks the type, parameter count, names (when both sides have them) and shapes before writing anything, restores \code{t} and \code{accum_count}, and does NOT restore hyperparameters (it warns when they differ). Exact continuation holds on the same device and dtype; CPU <-> GPU in f32 continues within float tolerance; across f16 and f32 it cannot be exact. Only read saved states you trust (\code{readRDS}).
#' @param momentum Momentum factor (default 0)
#' @examples
#' \donttest{
#' w <- ag_param(matrix(runif(4), 2, 2))
#' opt <- optimizer_sgd(list(w = w), lr = 0.01)
#'
#' # accumulate 4 micro-batches per update
#' opt4 <- optimizer_sgd(list(w = w), lr = 0.01, accumulate_steps = 4L)
#' }
#' @export
optimizer_sgd <- function(params, lr = 0.01, momentum = 0.0,
                          accumulate_steps = 1L, average = TRUE) {
  stopifnot(is.list(params))
  accumulate_steps <- as.integer(accumulate_steps)
  if (is.na(accumulate_steps) || accumulate_steps < 1L) {
    stop("accumulate_steps must be a positive integer")
  }
  env <- new.env(parent = emptyenv())
  params <- .ag_opt_unique_params(params)
  env$params   <- params
  env$lr       <- lr
  env$momentum <- momentum
  env$accumulate_steps <- accumulate_steps
  env$average          <- isTRUE(average)
  env$accum_count      <- 0L
  env$velocity <- lapply(params, function(p) {
    d <- .ag_data(p)
    matrix(0.0, nrow(d), ncol(d))
  })

  # step: update each parameter's value in place (reference semantics via
  # environment). Read-modify-write, so it goes through the mutable path:
  # assigning $data directly would leave a resident parameter's device buffer
  # holding the pre-update weights while the host copy moved on
  # (inst/docs/ag_data_contract.md).
  #
  # `grads` is optional: omit it to read the accumulated $grad (see
  # .ag_opt_grad_for), pass an env to use those gradients instead.
  env$step <- function(grads = NULL) {
    n <- .ag_opt_accum_tick(env)
    if (is.null(n)) return(invisible(FALSE))   # still filling the accumulation
    for (i in seq_along(env$params)) {
      p <- env$params[[i]]
      g <- .ag_opt_grad_for(p, grads, n)
      if (is.null(g)) next
      w <- .ag_data_mut(p)
      if (env$momentum > 0) {
        env$velocity[[i]] <- env$momentum * env$velocity[[i]] + g
        .ag_opt_store_weight(p, w - env$lr * env$velocity[[i]])
      } else {
        .ag_opt_store_weight(p, w - env$lr * g)
      }
    }
    invisible(TRUE)
  }

  env$zero_grad <- function() {
    for (i in seq_along(env$params)) {
      env$params[[i]]$grad <- NULL
    }
    # Resident gradients just went away, so the register that would rescue
    # them at the next tape reset has nothing left worth saving. Clearing it
    # avoids downloading gradients the optimizer has already consumed.
    .ag_forget_pending_grads()
    .ag_tape$nodes$reset()
  }

  # Checkpoint support (see .ag_opt_state): velocity and accum_count.
  env$state <- function() .ag_opt_state(env, "sgd", "velocity",
    list(lr = env$lr, momentum = env$momentum))
  env$load_state <- function(state) .ag_opt_load_state(env, state, "sgd", "velocity",
    list(lr = env$lr, momentum = env$momentum))

  class(env) <- "ag_optimizer_sgd"
  env
}

#' Autograd Optimizers
#'
#' @param params List of ag_param tensors, named or not (names are used only
#'   for display). The same tensor listed twice is kept once, with a warning.
#' @param lr Learning rate (default 1e-3)
#' @param beta1 First moment decay (default 0.9)
#' @param beta2 Second moment decay (default 0.999)
#' @param eps Stability constant (default 1e-8)
#' @param accumulate_steps Number of \code{backward()} passes to accumulate
#'   before a call to \code{$step()} updates the weights (default 1, no
#'   accumulation).  The bias-correction counter advances only on a real
#'   update, so accumulating \code{k} micro-batches behaves like one step on
#'   the larger batch rather than like \code{k} steps.
#' @param average When accumulating, divide the accumulated gradient by
#'   \code{accumulate_steps} (default \code{TRUE}).  See
#'   \code{\link{optimizer_sgd}}.
#' @return An optimizer environment with \code{step(grads)}, \code{zero_grad()},
#'   \code{state()} and \code{load_state(state)}. \code{state()} returns a
#'   versioned list (moments as host double matrices, \code{t},
#'   \code{accum_count}); \code{load_state()} checks the type, parameter
#'   count, names (when both sides have them) and shapes before writing
#'   anything, restores \code{t} and \code{accum_count}, and does NOT restore
#'   hyperparameters (it warns when they differ). Exact continuation holds on
#'   the same device and dtype; CPU <-> GPU in f32 continues within float
#'   tolerance; across f16 and f32 it cannot be exact. Only read saved states
#'   you trust (\code{readRDS}).
#'
#'   On the GPU the step always runs in F32, whatever \code{\link{ag_dtype}}
#'   is: the moments are F32, the gradient is converted to F32 before it is
#'   squared, and a weight held in f16 has an F32 master copy that the step
#'   updates and then copies into the f16 weight, so updates smaller than the
#'   f16 spacing still accumulate. \code{state()} includes these master
#'   weights, and \code{load_state()} installs them as the parameter values;
#'   load the optimizer state after the model's own weights.
#'
#'   No weight decay: for decoupled decay use \code{\link{optimizer_adamw}}.
#' @export
#' @examples
#' \donttest{
#' w <- ag_param(matrix(runif(4), 2, 2))
#' opt <- optimizer_adam(list(w = w), lr = 1e-3)
#' }
optimizer_adam <- function(params, lr = 1e-3, beta1 = 0.9, beta2 = 0.999,
                           eps = 1e-8, accumulate_steps = 1L, average = TRUE) {
  .ag_optimizer_adam_impl(params, lr, beta1, beta2, eps, accumulate_steps,
                          average, weight_decay = 0, type = "adam")
}

#' @rdname optimizer_adam
#' @details \code{optimizer_adamw()}: Adam with decoupled weight decay (Loshchilov & Hutter), as
#' \code{torch.optim.AdamW}: every step first shrinks the weight,
#' \code{w <- w * (1 - lr * weight_decay)}, then applies the Adam update. The
#' decay is not added to the gradient, so it does not enter the moments (that
#' would be L2 regularisation). It scales with the current \code{lr}, so a
#' learning-rate schedule changes it too.
#'
#' Everything else -- device step, F32 master weights, accumulation,
#' \code{state()} / \code{load_state()}, \code{\link{ag_capture_step}} -- is
#' as for \code{\link{optimizer_adam}}; the object inherits from
#' \code{ag_optimizer_adam}.
#' Returns: An optimizer environment, class \code{c("ag_optimizer_adamw", "ag_optimizer_adam")}.
#' @param weight_decay Decoupled weight decay factor (default 0.01), \code{>= 0}.
#' @examples
#' \donttest{
#' w <- ag_param(matrix(runif(4), 2, 2))
#' opt <- optimizer_adamw(list(w = w), lr = 1e-3, weight_decay = 0.01)
#' }
#' @export
optimizer_adamw <- function(params, lr = 1e-3, beta1 = 0.9, beta2 = 0.999,
                            eps = 1e-8, weight_decay = 0.01,
                            accumulate_steps = 1L, average = TRUE) {
  if (!is.numeric(weight_decay) || length(weight_decay) != 1L || !(weight_decay >= 0))
    stop("optimizer_adamw: weight_decay must be a non-negative number", call. = FALSE)
  .ag_optimizer_adam_impl(params, lr, beta1, beta2, eps, accumulate_steps,
                          average, weight_decay = weight_decay, type = "adamw")
}

# Hyperparameters recorded in state(). weight_decay only when non-zero, so a
# state saved before AdamW existed loads into optimizer_adam without a warning.
.ag_adam_hyper <- function(env) {
  h <- list(lr = env$lr, beta1 = env$beta1, beta2 = env$beta2, eps = env$eps)
  if (env$weight_decay != 0) h$weight_decay <- env$weight_decay
  h
}

.ag_optimizer_adam_impl <- function(params, lr, beta1, beta2, eps,
                                    accumulate_steps, average,
                                    weight_decay, type) {
  stopifnot(is.list(params))
  accumulate_steps <- as.integer(accumulate_steps)
  if (is.na(accumulate_steps) || accumulate_steps < 1L) {
    stop("accumulate_steps must be a positive integer")
  }
  env <- new.env(parent = emptyenv())
  params <- .ag_opt_unique_params(params)
  env$params <- params
  env$lr     <- lr
  env$beta1  <- beta1
  env$beta2  <- beta2
  env$eps    <- eps
  env$weight_decay <- weight_decay   # decoupled (AdamW); 0 for optimizer_adam
  env$type   <- type
  env$t      <- 0L
  env$accumulate_steps <- accumulate_steps
  env$average          <- isTRUE(average)
  env$accum_count      <- 0L
  # Moments live where the weights live. On the device that is the persistent
  # pool: they are read and written every step and never wanted on the host, so
  # keeping them as R matrices would download and re-upload both of them per
  # parameter per step -- the traffic the device step exists to remove.
  #
  # The decision is per-optimizer and made once, here, rather than per step: a
  # parameter set is either resident or it is not, and a mixture would mean the
  # step function had to branch on every parameter.
  env$resident <- all(vapply(params, function(p) !is.null(.ag_handle_of(p)),
                             logical(1))) && length(params) > 0L
  env$m <- lapply(params, function(p) .ag_opt_zero_like(p, env$resident))
  env$v <- lapply(params, function(p) .ag_opt_zero_like(p, env$resident))

  # `grads` is optional -- see the SGD step and .ag_opt_grad_for.
  env$step <- function(grads = NULL) {
    n <- .ag_opt_accum_tick(env)
    if (is.null(n)) return(invisible(FALSE))   # still filling the accumulation

    # Only a real update advances t. Counting the skipped calls would make the
    # bias correction think k times as many steps had happened.
    env$t <- env$t + 1L
    # Device steps are collected and run together after the loop: one graph of
    # native AdamW nodes for all of them (.ag_adam_step_device_fused) instead of
    # seven launches per parameter. Parameters are independent, so moving their
    # device steps after the host ones changes nothing numerically.
    dev_items <- list()
    for (i in seq_along(env$params)) {
      p <- env$params[[i]]
      # A resident step wants the gradient as a handle, not as numbers: that is
      # the download this stage removes. .ag_opt_grad_for keeps returning a
      # matrix for the host path (and for SGD, which has not been converted).
      g <- .ag_opt_grad_for(p, grads, n, as_matrix = !env$resident)
      if (is.null(g)) next

      # Residency is decided once, at construction, but it can lapse: switching
      # to the CPU frees the persistent pool, and a moment handle from before
      # that is a pointer into released memory. Checking here costs one integer
      # comparison and turns a use-after-free into an ordinary host step.
      if (env$resident && .ag_handle_live(env$m[[i]]) &&
          !is.null(.ag_handle_of(p))) {
        # The gradient may still arrive as a matrix: only ag_backward_resident()
        # keeps it on the device, and the ordinary backward() writes host
        # matrices into $grad. Uploading it is the right trade even so -- one
        # upload of the gradient against downloading the weight and both moments
        # and sending the weight back, which is what the host branch would cost
        # now that all three live on the device.
        # Uploaded as F32: the step works in F32, and rounding a host gradient
        # to f16 on the way would lose what the cast was meant to keep.
        gh <- if (.ag_is_handle(g)) g else
                .ag_handle(.ag_r_to_gpu(g, dtype = "f32", scope = "pass"), dim(g),
                           scope = "pass")
        dev_items[[length(dev_items) + 1L]] <- list(i = i, p = p, g = gh)
        next
      }

      # Moments may be handles here if residency lapsed mid-run (the device was
      # released). Materialise them once, so the arithmetic below -- and every
      # later step -- works on host matrices. A dead handle cannot be read, and
      # its running average is gone with the buffer; zeros are the honest
      # restart, and Adam recovers from them the way it does at step 1.
      if (.ag_is_handle(env$m[[i]])) {
        env$m[[i]] <- tryCatch(.ag_as_matrix(env$m[[i]]),
                                error = function(e) g * 0)
        env$v[[i]] <- tryCatch(.ag_as_matrix(env$v[[i]]),
                                error = function(e) g * 0)
      }

      env$m[[i]] <- env$beta1 * env$m[[i]] + (1 - env$beta1) * g
      env$v[[i]] <- env$beta2 * env$v[[i]] + (1 - env$beta2) * g^2

      m_hat <- env$m[[i]] / (1 - env$beta1^env$t)
      v_hat <- env$v[[i]] / (1 - env$beta2^env$t)

      # Read-modify-write on the parameter: see the SGD step above and
      # inst/docs/ag_data_contract.md.
      w <- .ag_data_mut(p)
      # Decoupled decay first (AdamW), as the native kernel: w*(1 - lr*wd) - ...
      .ag_opt_store_weight(p, w * (1 - env$lr * env$weight_decay) -
                              env$lr * m_hat / (sqrt(v_hat) + env$eps))
    }

    # Fused when enabled and every item is eligible (F32, live handles); the
    # fused step refuses all-or-nothing, so on FALSE nothing was applied and
    # the per-op path below takes every item.
    if (length(dev_items) &&
        !(.ag_adam_fused_enabled() && .ag_adam_step_device_fused(env, dev_items))) {
      for (it in dev_items) .ag_adam_step_device(env, it$i, it$p, it$g)
    }
    invisible(TRUE)
  }

  env$zero_grad <- function() {
    for (i in seq_along(env$params)) {
      env$params[[i]]$grad <- NULL
    }
    # Resident gradients just went away, so the register that would rescue
    # them at the next tape reset has nothing left worth saving. Clearing it
    # avoids downloading gradients the optimizer has already consumed.
    .ag_forget_pending_grads()
    .ag_tape$nodes$reset()
  }

  # Checkpoint support (see .ag_opt_state): m, v, t and accum_count.
  env$state <- function() .ag_opt_state(env, env$type, c("m", "v"),
    .ag_adam_hyper(env), master = TRUE)
  env$load_state <- function(state) .ag_opt_load_state(env, state, env$type, c("m", "v"),
    .ag_adam_hyper(env))

  class(env) <- if (identical(type, "adamw")) c("ag_optimizer_adamw", "ag_optimizer_adam")
                else "ag_optimizer_adam"
  env
}

#' @export
print.ag_optimizer_adamw <- function(x, ...) {
  cat("AdamW optimizer | lr =", x$lr,
      "| beta1 =", x$beta1, "| beta2 =", x$beta2,
      "| weight_decay =", x$weight_decay,
      "| step =", x$t,
      "| params:", length(x$params), "\n")
  invisible(x)
}

#' @export
print.ag_optimizer_sgd <- function(x, ...) {
  cat("SGD optimizer | lr =", x$lr, "| momentum =", x$momentum,
      "| params:", length(x$params), "\n")
  invisible(x)
}

#' @export
print.ag_optimizer_adam <- function(x, ...) {
  cat("Adam optimizer | lr =", x$lr,
      "| beta1 =", x$beta1, "| beta2 =", x$beta2,
      "| step =", x$t,
      "| params:", length(x$params), "\n")
  invisible(x)
}

# ============================================================================
# Convenience: dense layer with parameter management
# ============================================================================

#' Create a dense layer with learnable parameters
#'
#' Returns a closure-based layer.  Because ag_param uses environment semantics,
#' the optimizer updates W and b in-place, and forward() always uses the latest
#' weights.
#'
#' @param in_features Input dimension
#' @param out_features Output dimension
#' @param activation "relu", "sigmoid", "tanh", "softmax", or NULL
#' @param init Weight initialisation, \code{[out_features, in_features]}:
#'   \describe{
#'     \item{\code{"glorot_uniform"}}{(default) uniform on
#'       \eqn{\pm\sqrt{6/(in+out)}}; unchanged from earlier versions, same
#'       random stream for the same seed.}
#'     \item{\code{"orthogonal"}}{orthogonal rows (out <= in) or columns
#'       (out > in), uniform over orthogonal matrices (QR of a Gaussian matrix
#'       with the sign of R's diagonal folded into Q). Draws from R's RNG
#'       (\code{rnorm}), so \code{set.seed} reproduces it.}
#'     \item{a function}{\code{function(out, in)} returning the matrix.}
#'     \item{a matrix}{used as is; no random numbers are drawn.}
#'   }
#'   The bias always starts at zero. \code{init} only shapes a new layer:
#'   \code{\link{ag_load_model}} overwrites every weight from the file.
#' @param gain Multiplier for the string initialisations (e.g. \code{sqrt(2)}
#'   for tanh/ReLU layers, \code{0.01} for a policy head). A function or matrix
#'   \code{init} carries its own scale, so \code{gain} must stay 1 with them.
#' @return List with \code{W}, \code{b}, \code{forward(x)}, \code{parameters()}
#'   (and \code{params()}, the same function, kept for compatibility)
#' @export
#' @examples
#' \donttest{
#' layer <- ag_linear(4L, 8L, activation = "relu")
#' x     <- ag_tensor(matrix(runif(4 * 16), 4, 16))
#' out   <- layer$forward(x)
#' head  <- ag_linear(8L, 2L, init = "orthogonal", gain = 0.01)
#' }
ag_linear <- function(in_features, out_features, activation = NULL,
                      init = "glorot_uniform", gain = 1) {
  W <- ag_param(.ag_linear_init(init, gain, out_features, in_features))
  b <- ag_param(matrix(0.0, out_features, 1L))

  forward <- function(x) {
    out <- ag_add(ag_matmul(W, x), b)
    act <- if (is.null(activation)) "none" else activation
    switch(act,
      "relu"    = ag_relu(out),
      "sigmoid" = ag_sigmoid(out),
      "tanh"    = ag_tanh(out),
      "softmax" = ag_softmax(out),
      out
    )
  }

  # $parameters() is the method (as every other layer and torch); $params() is
  # an alias kept for existing code -- the same function, so the same list in
  # the same order (save / load and the optimizers depend on it).
  parameters <- function() list(W = W, b = b)
  list(W = W, b = b, forward = forward, parameters = parameters,
       params = parameters)
}

# Initial weight matrix [out, in] for ag_linear(). Validation first, so a bad
# argument never consumes random numbers.
.ag_linear_init <- function(init, gain, out, inp) {
  if (!is.numeric(gain) || length(gain) != 1L || !is.finite(gain))
    stop("ag_linear: gain must be a single finite number", call. = FALSE)

  if (is.character(init)) {
    init <- match.arg(init, c("glorot_uniform", "orthogonal"))
    W <- switch(init,
      glorot_uniform = {
        limit <- sqrt(6.0 / (inp + out))
        matrix(runif(out * inp, -limit, limit), out, inp)
      },
      orthogonal = .ag_orthogonal(out, inp))
    return(if (gain == 1) W else gain * W)
  }

  if (gain != 1)
    stop("ag_linear: gain applies to string inits only; scale a function or ",
         "matrix init yourself", call. = FALSE)
  W <- if (is.function(init)) init(out, inp) else init
  if (!is.matrix(W) || !is.numeric(W))
    stop("ag_linear: init must be \"glorot_uniform\", \"orthogonal\", a ",
         "function(out, in) or a numeric matrix", call. = FALSE)
  if (!identical(dim(W), as.integer(c(out, inp))))
    stop(sprintf("ag_linear: init matrix is %dx%d, expected %dx%d (out x in)",
                 nrow(W), ncol(W), out, inp), call. = FALSE)
  if (!all(is.finite(W)))
    stop("ag_linear: init matrix contains NA, NaN or Inf", call. = FALSE)
  storage.mode(W) <- "double"
  W
}

# Haar-uniform orthogonal [rows, cols]: QR of a Gaussian matrix taken on the
# tall orientation (QR needs rows >= cols), Q's columns multiplied by the sign
# of R's diagonal -- without that the distribution is not uniform. A zero on
# the diagonal (probability 0, but sign() would zero a column) counts as +1.
.ag_orthogonal <- function(rows, cols) {
  tall <- rows >= cols
  n <- max(rows, cols); k <- min(rows, cols)
  q <- qr(matrix(stats::rnorm(n * k), n, k))
  s <- sign(diag(qr.R(q)))
  s[s == 0] <- 1
  Q <- qr.Q(q) * rep(s, each = n)
  if (tall) Q else t(Q)
}

# Null-coalescing helper (internal)
`%||%` <- function(a, b) if (!is.null(a)) a else b

# ============================================================================
# Missing ops: ag_sum, ag_mean, ag_log, ag_exp,
#              ag_reshape, ag_transpose, ag_clamp, ag_pow
# ============================================================================

#' Sum all elements (or along a dim): out = sum(x)
#'
#' @param x ag_tensor
#' @param dim NULL (all), 1 (row-wise), or 2 (col-wise)
#' @param keepdim Logical: keep size-1 dimensions
#' @return scalar (or reduced) ag_tensor
#' @export
ag_sum <- function(x, dim = NULL, keepdim = FALSE) {
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  # on the device the input stays there (a handle; pending in graph mode)
  x_data <- if (device == "gpu") .ag_operand(x) else .ag_data(x)
  if (device == "gpu") {
    if (is.null(dim)) {
      out_data <- .ag_gpu_sum_all(x_data)
    } else if (dim == 1L) {
      out_data <- .ag_gpu_sum_rows(x_data)   # [nrow,1] — keepdim=TRUE same shape
    } else {
      out_data <- .ag_gpu_sum_cols(x_data)   # [1,ncol] — keepdim=TRUE same shape
    }
  } else if (is.null(dim)) {
    out_data <- matrix(sum(x_data))
  } else if (dim == 1L) {
    # dim=1: reduce rows → [nrow,1]
    out_data <- matrix(rowSums(x_data), nrow(x_data), 1L)
  } else {
    # dim=2: reduce cols → [1,ncol]; keepdim keeps shape [1,ncol]
    out_data <- matrix(colSums(x_data), 1L, ncol(x_data))
  }
  out <- .ag_wrap_result(out_data, device)
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad
  if (out$requires_grad) {
    orig_shape <- .ag_dim(x_data)
    dim_arg    <- dim
    grad_fn <- function(grad_out) {
      if (is.null(dim_arg)) {
        list(x = matrix(as.numeric(grad_out), orig_shape[1L], orig_shape[2L]))
      } else if (dim_arg == 1L) {
        # grad_out [nrow,1] → broadcast to [nrow,ncol]
        g <- matrix(grad_out, orig_shape[1L], 1L)
        list(x = matrix(g, orig_shape[1L], orig_shape[2L]))
      } else {
        # grad_out [1,ncol] → broadcast to [nrow,ncol]
        g <- matrix(grad_out, 1L, orig_shape[2L])
        list(x = matrix(rep(g, each = orig_shape[1L]), orig_shape[1L], orig_shape[2L]))
      }
    }
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "sum", in_shape = orig_shape,
              scale = 1)
  }
  out
}

#' Mean of elements (or along a dim)
#'
#' @param x ag_tensor
#' @param dim NULL (all), 1 (row-wise), or 2 (col-wise)
#' @param keepdim Logical
#' @return ag_tensor
#' @export
ag_mean <- function(x, dim = NULL, keepdim = FALSE) {
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  # on the device the input stays there (a handle; pending in graph mode)
  x_data <- if (device == "gpu") .ag_operand(x) else .ag_data(x)
  n_all  <- if (.ag_is_handle(x_data)) prod(.ag_dim(x_data)) else length(x_data)
  if (device == "gpu") {
    if (is.null(dim)) {
      out_data <- .ag_gpu_mean_all(x_data)
      n_div    <- n_all
    } else if (dim == 1L) {
      out_data <- .ag_gpu_mean_rows(x_data)   # [nrow,1]
      n_div    <- .ag_ncol(x_data)
    } else {
      out_data <- .ag_gpu_mean_cols(x_data)   # [1,ncol]
      n_div    <- .ag_nrow(x_data)
    }
  } else if (is.null(dim)) {
    out_data <- matrix(mean(x_data))
    n_div    <- n_all
  } else if (dim == 1L) {
    # dim=1: reduce rows → [nrow,1]
    out_data <- matrix(rowMeans(x_data), nrow(x_data), 1L)
    n_div    <- ncol(x_data)
  } else {
    # dim=2: reduce cols → [1,ncol]
    out_data <- matrix(colMeans(x_data), 1L, ncol(x_data))
    n_div    <- nrow(x_data)
  }
  out <- .ag_wrap_result(out_data, device)
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad
  if (out$requires_grad) {
    orig_shape <- .ag_dim(x_data)
    dim_arg    <- dim
    grad_fn <- function(grad_out) {
      if (is.null(dim_arg)) {
        list(x = matrix(as.numeric(grad_out) / n_div, orig_shape[1L], orig_shape[2L]))
      } else if (dim_arg == 1L) {
        # grad_out [nrow,1] → broadcast to [nrow,ncol]
        g <- matrix(grad_out, orig_shape[1L], 1L)
        list(x = matrix(g / n_div, orig_shape[1L], orig_shape[2L]))
      } else {
        # grad_out [1,ncol] → broadcast to [nrow,ncol]
        g <- matrix(grad_out, 1L, orig_shape[2L])
        list(x = matrix(rep(g, each = orig_shape[1L]) / n_div,
                        orig_shape[1L], orig_shape[2L]))
      }
    }
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "sum", in_shape = orig_shape,
              scale = 1 / n_div)
  }
  out
}

#' @rdname ag_exp
#' @details \code{ag_log()}: 
#' Returns: ag_tensor
#' @export
ag_log <- function(x) {
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  if (device == "gpu") {
    x_data <- .ag_operand(x)
    out    <- .ag_wrap_result(.ag_gpu_log(x_data), device)
  } else {
    x_data <- .ag_data(x)
    out    <- ag_tensor(log(x_data), device = device)
  }
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad
  if (out$requires_grad) {
    x_snap <- x_data
    grad_fn <- function(grad_out) list(x = grad_out / .ag_as_matrix(x_snap))
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "log", x_snap = x_snap)
  }
  out
}

#' Element-wise Unary Operations (autograd)
#'
#' @param x ag_tensor
#' @return ag_tensor
#' @export
ag_exp <- function(x) {
  device  <- if (is_ag_tensor(x)) x$device else "cpu"
  if (device == "gpu") {
    e_val <- .ag_gpu_exp(.ag_operand(x))     # a handle: stays on the device
    out   <- .ag_wrap_result(e_val, device)
  } else {
    e_val <- exp(.ag_data(x))
    out   <- ag_tensor(e_val, device = device, dtype = .ag_device_state$dtype)
  }
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad
  if (out$requires_grad) {
    # d exp(x) = exp(x): the output itself is the multiplier
    e_snap <- e_val
    grad_fn <- function(grad_out) list(x = grad_out * .ag_as_matrix(e_snap))
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "elemwise_mul", mult = e_snap)
  }
  out
}

# sin / cos share one body: `f` the R function, `gpu` the device op, `df` the
# derivative as a function of x (on the same device as the forward).
.ag_trig <- function(x, f, gpu, df) {
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  out <- if (device == "gpu") .ag_wrap_result(gpu(.ag_operand(x)), device) else
    ag_tensor(f(.ag_data(x)), device = device, dtype = .ag_device_state$dtype)
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad
  if (out$requires_grad) {
    d_snap <- df(x)
    grad_fn <- function(grad_out) list(x = grad_out * .ag_as_matrix(d_snap))
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "elemwise_mul", mult = d_snap)
  }
  out
}

#' @rdname ag_exp
#' @details \code{ag_sin()}: 
#' Returns: ag_tensor
#' @export
ag_sin <- function(x) {
  .ag_trig(x, sin, .ag_gpu_sin, function(x) {
    if (is_ag_tensor(x) && x$device == "gpu") .ag_gpu_cos(.ag_operand(x)) else cos(.ag_data(x))
  })
}

#' @rdname ag_exp
#' @export
ag_cos <- function(x) {
  .ag_trig(x, cos, .ag_gpu_cos, function(x) {
    if (is_ag_tensor(x) && x$device == "gpu") .ag_gpu_scale(.ag_gpu_sin(.ag_operand(x)), -1) else
      -sin(.ag_data(x))
  })
}

#' Reshape tensor
#'
#' @param x ag_tensor
#' @param nrow New number of rows (use -1 to infer)
#' @param ncol New number of columns (use -1 to infer)
#' @return ag_tensor with new shape, same data
#' @export
ag_reshape <- function(x, nrow, ncol) {
  device     <- if (is_ag_tensor(x)) x$device else "cpu"
  # On the GPU the operand stays on the device (a handle inside a recording or
  # in graph mode): its shape from the accessor, no download.
  x_data     <- if (device == "gpu") .ag_operand(x) else .ag_data(x)
  orig_shape <- if (device == "gpu") as.integer(.ag_dim(x_data)) else dim(x_data)
  n          <- if (device == "gpu") prod(orig_shape) else length(x_data)
  nrow       <- if (nrow == -1L) n %/% ncol else as.integer(nrow)
  ncol       <- if (ncol == -1L) n %/% nrow else as.integer(ncol)
  if (device == "gpu") {
    if (nrow * ncol != n)
      stop(sprintf("ag_reshape: %d x %d does not hold the %d elements of x",
                   nrow, ncol, n), call. = FALSE)
    out <- .ag_wrap_result(.ag_gpu_reshape(x_data, nrow, ncol), device)
  } else {
    out <- ag_tensor(matrix(x_data, nrow, ncol), device = device)
  }
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad
  if (out$requires_grad) {
    grad_fn <- function(grad_out) {
      list(x = matrix(grad_out, orig_shape[1L], orig_shape[2L]))
    }
    out$grad_fn <- grad_fn
    # op record: the graph backward (ag_capture_step) reshapes g back to
    # [nrow_x, ncol_x] in one node instead of falling back to the closures.
    ag_record(out, grad_fn, list(x = x), op = "reshape",
              nrow_x = as.integer(orig_shape[1L]), ncol_x = as.integer(orig_shape[2L]))
  }
  out
}

#' Transpose a tensor
#'
#' @param x ag_tensor
#' @return ag_tensor with rows and columns swapped
#' @export
ag_transpose <- function(x) {
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  if (device == "gpu") {
    out <- .ag_wrap_result(.ag_gpu_transpose(.ag_operand(x)), device)
  } else {
    out <- ag_tensor(t(.ag_data(x)), device = device)
  }
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad
  if (out$requires_grad) {
    grad_fn <- function(grad_out) list(x = t(grad_out))
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "transpose")
  }
  out
}

#' Permute the axes packed in the rows of a tensor
#'
#' ag_* tensors are \code{[features, batch]}; a multi-axis sample is packed in
#' the rows, as \code{\link{ag_conv2d}} does with \code{[C*H*W, B]}. Each
#' column of \code{x} is read as \code{array(col, shape)} (\code{shape[1]}
#' varies fastest) and replaced by \code{aperm(array(col, shape), perm)}; the
#' batch (columns) never moves -- use \code{\link{ag_transpose}} for that.
#'
#' On the GPU it is one permute made contiguous on the device, for up to 4
#' axes (with the batch, ggml's 5 dimensions); the CPU takes any number. The
#' gradient is the inverse permutation.
#'
#' @param x ag_tensor (or matrix) \code{[prod(shape), B]}.
#' @param shape Integer vector: the axes of one sample.
#' @param perm A permutation of \code{seq_along(shape)}, as in
#'   \code{\link[base]{aperm}}: output axis \code{j} is input axis \code{perm[j]}.
#' @return ag_tensor \code{[prod(shape), B]}, each column of shape
#'   \code{shape[perm]}.
#' @export
#' @examples
#' # two samples of shape (2, 3, 4): swap the last two axes
#' x <- ag_tensor(matrix(1:48, 24, 2), device = "cpu")
#' y <- ag_permute(x, c(2, 3, 4), c(1, 3, 2))
#' all.equal(as.matrix(y)[, 1],
#'           as.vector(aperm(array(1:24, c(2, 3, 4)), c(1, 3, 2))))
ag_permute <- function(x, shape, perm) {
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  shape  <- as.integer(shape)
  perm   <- as.integer(perm)
  k      <- length(shape)
  if (k < 1L || anyNA(shape) || any(shape < 1L))
    stop("ag_permute: shape must be a vector of positive integers", call. = FALSE)
  if (length(perm) != k || anyNA(perm) || !identical(sort(perm), seq_len(k)))
    stop(sprintf("ag_permute: perm must be a permutation of 1:%d", k), call. = FALSE)
  if (device == "gpu" && k > 4L)
    stop(sprintf("ag_permute: at most 4 axes on the GPU (got %d); the CPU takes any number", k),
         call. = FALSE)
  x_data <- if (device == "gpu") .ag_operand(x) else .ag_data(x)
  nr <- if (device == "gpu") .ag_nrow(x_data) else nrow(x_data)
  nc <- if (device == "gpu") .ag_ncol(x_data) else ncol(x_data)
  if (nr != prod(shape))
    stop(sprintf("ag_permute: x has %d rows; prod(shape) is %d", nr, prod(shape)),
         call. = FALSE)

  if (device == "gpu") {
    out <- .ag_wrap_result(.ag_gpu_permute(x_data, shape, perm), device)
  } else {
    out <- ag_tensor(.ag_permute_host(x_data, shape, perm), device = device)
  }
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad
  if (out$requires_grad) {
    inv <- order(perm); out_shape <- shape[perm]
    grad_fn <- function(grad_out)
      list(x = .ag_permute_host(.ag_as_matrix(grad_out), out_shape, inv))
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "permute", shape = shape, perm = perm)
  }
  out
}

# Host form of ag_permute: aperm over the sample axes, batch kept last.
.ag_permute_host <- function(m, shape, perm) {
  B <- ncol(m)
  a <- aperm(array(m, c(shape, B)), c(perm, length(shape) + 1L))
  matrix(a, prod(shape), B)
}

#' Slice a range of rows
#'
#' Returns rows \code{from + 1} to \code{from + n} of \code{x} (\code{from} is
#' 0-based), e.g. one field of a packed batch read with
#' \code{\link{ag_get_rows}}. On the GPU it is a view made contiguous on the
#' device, with nothing crossing the bus; inside \code{\link{ag_capture}()}
#' \code{from} and \code{n} are constants of the recording.
#'
#' The gradient is \code{g} in the sliced rows and zero elsewhere.
#'
#' @param x ag_tensor (or matrix) with at least \code{from + n} rows
#' @param from 0-based index of the first row
#' @param n Number of rows
#' @return ag_tensor of shape \code{n x ncol(x)}
#' @export
#' @examples
#' x <- ag_tensor(matrix(1:12, 4, 3))
#' as.matrix(ag_slice_rows(x, 1, 2))
ag_slice_rows <- function(x, from, n) {
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  x_data <- if (device == "gpu") .ag_operand(x) else .ag_data(x)
  if (!is.matrix(x_data) && !.ag_is_handle(x_data)) x_data <- matrix(x_data, ncol = 1L)
  nr <- .ag_nrow(x_data)
  ok <- function(v) is.numeric(v) && length(v) == 1L && !is.na(v) && v == round(v)
  if (!ok(from) || from < 0)
    stop("ag_slice_rows: from must be a non-negative whole number", call. = FALSE)
  if (!ok(n) || n < 1)
    stop("ag_slice_rows: n must be a positive whole number", call. = FALSE)
  if (from + n > nr)
    stop(sprintf("ag_slice_rows: rows %d..%d are outside x (%d rows)",
                 as.integer(from), as.integer(from + n - 1), nr), call. = FALSE)
  from <- as.integer(from); n <- as.integer(n)

  if (device == "gpu") {
    out <- .ag_wrap_result(.ag_gpu_slice_rows(x_data, from, n), device)
  } else {
    out <- ag_tensor(x_data[from + seq_len(n), , drop = FALSE], device = device)
  }
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad
  if (out$requires_grad) {
    nc <- .ag_ncol(x_data)
    grad_fn <- function(grad_out) {
      dx <- matrix(0, nr, nc)
      dx[from + seq_len(n), ] <- .ag_as_matrix(grad_out)
      list(x = dx)
    }
    out$grad_fn <- grad_fn
    # graph rule: pad g with `from` zero rows before and the rest after
    ag_record(out, grad_fn, list(x = x), op = "slice_rows",
              from = from, n = n, nrow_x = nr)
  }
  out
}

#' Concatenate two tensors by rows
#'
#' Stacks \code{a} above \code{b}, like \code{rbind(a, b)}: both must have the
#' same number of columns (the batch). Typical use is a critic input built from
#' observations and an action computed by the actor. The gradient of \code{a}
#' is rows \code{1..nrow(a)} of the incoming gradient and that of \code{b} the
#' rest; an operand without gradient gets none.
#'
#' @param a,b ag_tensors (or matrices) with the same number of columns
#' @return ag_tensor of shape \code{(nrow(a) + nrow(b)) x ncol(a)}
#' @seealso \code{\link{ag_slice_rows}}
#' @export
#' @examples
#' a <- ag_tensor(matrix(1:6, 2, 3)); b <- ag_tensor(matrix(7:9, 1, 3))
#' as.matrix(ag_concat_rows(a, b))
ag_concat_rows <- function(a, b) {
  device <- .ag_result_device(a, b)
  if (is_ag_tensor(a) && is_ag_tensor(b) &&
      !identical(a$dtype %||% "f32", b$dtype %||% "f32"))
    stop(sprintf("ag_concat_rows: a is %s, b is %s; the dtypes must match",
                 a$dtype, b$dtype), call. = FALSE)
  as_op <- function(t) {
    d <- if (device == "gpu") .ag_operand(t) else .ag_data(t)
    if (!is.matrix(d) && !.ag_is_handle(d)) d <- matrix(d, ncol = 1L)
    d
  }
  a_data <- as_op(a); b_data <- as_op(b)
  ra <- .ag_nrow(a_data); rb <- .ag_nrow(b_data); nc <- .ag_ncol(a_data)
  if (.ag_ncol(b_data) != nc)
    stop(sprintf(paste0("ag_concat_rows: a has %d columns, b has %d; both must ",
                        "have the batch size as columns"), nc, .ag_ncol(b_data)),
         call. = FALSE)

  if (device == "gpu") {
    out <- .ag_wrap_result(.ag_gpu_concat_rows(a_data, b_data), device)
  } else {
    out <- ag_tensor(rbind(a_data, b_data), device = device)
  }
  ga_on <- is_ag_tensor(a) && isTRUE(a$requires_grad)
  gb_on <- is_ag_tensor(b) && isTRUE(b$requires_grad)
  out$requires_grad <- ga_on || gb_on
  if (out$requires_grad) {
    grad_fn <- function(grad_out) {
      g <- .ag_as_matrix(grad_out)
      list(a = if (ga_on) g[seq_len(ra), , drop = FALSE],
           b = if (gb_on) g[ra + seq_len(rb), , drop = FALSE])
    }
    out$grad_fn <- grad_fn
    # graph rule: a row slice of g for each operand that wants a gradient
    ag_record(out, grad_fn, list(a = a, b = b), op = "concat_rows",
              nrow_a = ra, nrow_b = rb)
  }
  out
}

#' Slice a range of columns
#'
#' Returns columns \code{from + 1} to \code{from + n} of \code{x} (\code{from}
#' is 0-based), e.g. one time step of a sequence packed along the batch axis.
#' The column counterpart of \code{\link{ag_slice_rows}}: on the GPU a view made
#' contiguous on the device, with nothing crossing the bus; inside
#' \code{\link{ag_capture}()} \code{from} and \code{n} are constants of the
#' recording.
#'
#' The gradient is \code{g} in the sliced columns and zero elsewhere.
#'
#' @param x ag_tensor (or matrix) with at least \code{from + n} columns
#' @param from 0-based index of the first column
#' @param n Number of columns
#' @return ag_tensor of shape \code{nrow(x) x n}
#' @seealso \code{\link{ag_concat_cols}}, \code{\link{ag_slice_rows}}
#' @export
#' @examples
#' x <- ag_tensor(matrix(1:12, 3, 4))
#' as.matrix(ag_slice_cols(x, 1, 2))
ag_slice_cols <- function(x, from, n) {
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  x_data <- if (device == "gpu") .ag_operand(x) else .ag_data(x)
  if (!is.matrix(x_data) && !.ag_is_handle(x_data)) x_data <- matrix(x_data, ncol = 1L)
  nr <- .ag_nrow(x_data); nc <- .ag_ncol(x_data)
  ok <- function(v) is.numeric(v) && length(v) == 1L && !is.na(v) && v == round(v)
  if (!ok(from) || from < 0)
    stop("ag_slice_cols: from must be a non-negative whole number", call. = FALSE)
  if (!ok(n) || n < 1)
    stop("ag_slice_cols: n must be a positive whole number", call. = FALSE)
  if (from + n > nc)
    stop(sprintf("ag_slice_cols: columns %d..%d are outside x (%d columns)",
                 as.integer(from), as.integer(from + n - 1), nc), call. = FALSE)
  from <- as.integer(from); n <- as.integer(n)

  if (device == "gpu") {
    out <- .ag_wrap_result(.ag_gpu_slice_cols(x_data, from, n), device)
  } else {
    out <- ag_tensor(x_data[, from + seq_len(n), drop = FALSE], device = device)
  }
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad
  if (out$requires_grad) {
    grad_fn <- function(grad_out) {
      dx <- matrix(0, nr, nc)
      dx[, from + seq_len(n)] <- .ag_as_matrix(grad_out)
      list(x = dx)
    }
    out$grad_fn <- grad_fn
    # graph rule: pad g with `from` zero columns before and the rest after
    ag_record(out, grad_fn, list(x = x), op = "slice_cols",
              from = from, n = n, ncol_x = nc)
  }
  out
}

#' Concatenate tensors by columns
#'
#' \code{cbind} for ag_tensors: joins any number of tensors with the same
#' number of rows side by side, in the order given -- e.g. the per-step outputs
#' of a recurrent layer into one \code{[hidden, T * B]} matrix. Pass the tensors
#' as arguments, \code{ag_concat_cols(a, b, c)}, or as one list,
#' \code{ag_concat_cols(list(a, b, c))} (then no further arguments).
#'
#' One node on the tape whatever the number of inputs. On the GPU the join is a
#' balanced tree of \code{ggml_concat} along the columns, so a long list is
#' \code{log2(T)} deep rather than a chain. The gradient of each input is its
#' own columns of the incoming gradient; an input without gradient gets none.
#' A single input is returned as it is (the same tensor, no copy, no tape
#' node). All tensors must share the dtype.
#'
#' @param ... ag_tensors (or matrices) with the same number of rows, or one
#'   list of them
#' @return ag_tensor with the rows of the inputs and the sum of their columns
#' @seealso \code{\link{ag_slice_cols}}, \code{\link{ag_concat_rows}}
#' @export
#' @examples
#' a <- ag_tensor(matrix(1:4, 2, 2)); b <- ag_tensor(matrix(5:6, 2, 1))
#' as.matrix(ag_concat_cols(a, b))
#' as.matrix(ag_concat_cols(list(b, a, b)))
ag_concat_cols <- function(...) {
  args <- list(...)
  if (length(args) >= 1L && is.list(args[[1L]]) && !is_ag_tensor(args[[1L]])) {
    if (length(args) > 1L)
      stop("ag_concat_cols: pass the tensors as arguments or as one list, not both",
           call. = FALSE)
    xs <- args[[1L]]
  } else {
    xs <- args
  }
  if (!length(xs)) stop("ag_concat_cols: no tensors given", call. = FALSE)
  if (length(xs) == 1L) {
    x <- xs[[1L]]
    return(if (is_ag_tensor(x)) x else ag_tensor(as.matrix(x)))
  }

  device <- do.call(.ag_result_device, unname(xs))
  dts <- vapply(xs, function(t) if (is_ag_tensor(t)) t$dtype %||% "f32" else NA_character_,
                character(1))
  known <- which(!is.na(dts))
  if (length(known) > 1L) {
    k <- known[dts[known] != dts[known[1L]]]
    if (length(k))
      stop(sprintf("ag_concat_cols: input %d is %s, input %d is %s; the dtypes must match",
                   known[1L], dts[known[1L]], k[1L], dts[k[1L]]), call. = FALSE)
  }
  as_op <- function(t) {
    d <- if (device == "gpu") .ag_operand(t) else .ag_data(t)
    if (!is.matrix(d) && !.ag_is_handle(d)) d <- matrix(d, ncol = 1L)
    d
  }
  datas <- lapply(xs, as_op)
  nrs <- vapply(datas, function(d) as.integer(.ag_nrow(d)), integer(1))
  ncs <- vapply(datas, function(d) as.integer(.ag_ncol(d)), integer(1))
  bad <- which(nrs != nrs[1L])
  if (length(bad))
    stop(sprintf(paste0("ag_concat_cols: input %d has %d rows, input 1 has %d; ",
                        "all inputs must have the same number of rows"),
                 bad[1L], nrs[bad[1L]], nrs[1L]), call. = FALSE)
  nr <- nrs[1L]

  if (device == "gpu") {
    out <- .ag_wrap_result(.ag_gpu_concat_cols(datas, nr, sum(ncs)), device)
  } else {
    out <- ag_tensor(do.call(cbind, unname(datas)), device = device)
  }
  on   <- vapply(xs, function(t) is_ag_tensor(t) && isTRUE(t$requires_grad), logical(1))
  offs <- c(0L, cumsum(ncs))[seq_along(ncs)]
  out$requires_grad <- any(on)
  if (out$requires_grad) {
    nms <- paste0("x", seq_along(xs))
    grad_fn <- function(grad_out) {
      g <- .ag_as_matrix(grad_out)
      res <- lapply(seq_along(xs), function(k)
        if (on[k]) g[, offs[k] + seq_len(ncs[k]), drop = FALSE])
      names(res) <- nms
      res
    }
    out$grad_fn <- grad_fn
    # graph rule: a column slice of g for each input that wants a gradient
    ag_record(out, grad_fn, stats::setNames(unname(xs), nms), op = "concat_cols",
              nrow = nr, col_off = offs, ncols = ncs)
  }
  out
}

#' Element-wise clamp
#'
#' Clamps values to \code{[lo, hi]}.  Gradient is 1 inside the interval,
#' 0 at the boundary (straight-through estimator).
#'
#' @param x ag_tensor
#' @param lo Lower bound (default \code{-Inf})
#' @param hi Upper bound (default \code{Inf})
#' @return ag_tensor
#' @export
ag_clamp <- function(x, lo = -Inf, hi = Inf) {
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  lo_fin <- if (is.finite(lo)) lo else -3.402823e+38
  hi_fin <- if (is.finite(hi)) hi else  3.402823e+38
  if (device == "gpu") {
    x_data <- .ag_operand(x)
    out    <- .ag_wrap_result(.ag_gpu_clamp(x_data, lo_fin, hi_fin), device)
  } else {
    x_data <- .ag_data(x)
    out    <- ag_tensor(pmin(pmax(x_data, lo), hi), device = device)
  }
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad
  if (out$requires_grad) {
    # 1 strictly inside (lo, hi), 0 on and outside -- built on the device when
    # x is there (.ag_gpu_clamp_mask has the same boundary rule)
    mask <- if (.ag_is_handle(x_data)) .ag_gpu_clamp_mask(x_data, lo_fin, hi_fin)
            else (x_data > lo & x_data < hi) * 1.0
    grad_fn <- function(grad_out) list(x = grad_out * .ag_as_matrix(mask))
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "elemwise_mul", mult = mask)
  }
  out
}

#' Element-wise power
#'
#' @param x ag_tensor
#' @param p Numeric exponent (scalar, not tracked for gradients)
#' @return ag_tensor
#' @export
ag_pow <- function(x, p) {
  device <- if (is_ag_tensor(x)) x$device else "cpu"
  if (device == "gpu") {
    x_data <- .ag_operand(x)
    out    <- .ag_wrap_result(.ag_gpu_pow(x_data, p), device)
  } else {
    x_data <- .ag_data(x)
    out    <- ag_tensor(x_data ^ p, device = device)
  }
  out$requires_grad <- is_ag_tensor(x) && x$requires_grad
  if (out$requires_grad) {
    x_snap <- x_data
    # p = 0: x^0 is a constant, so the gradient is exactly zero -- not
    # 0 * x^-1, which is NaN at x = 0.
    grad_fn <- if (p == 0) {
      function(grad_out) list(x = grad_out * 0)
    } else {
      function(grad_out) list(x = grad_out * p * .ag_as_matrix(x_snap) ^ (p - 1))
    }
    out$grad_fn <- grad_fn
    ag_record(out, grad_fn, list(x = x), op = "pow", x_snap = x_snap, p = p)
  }
  out
}

# ============================================================================
# Device utility helpers
# ============================================================================

# Return "gpu" if any input tensor is on GPU, else "cpu".
.ag_result_device <- function(...) {
  args <- list(...)
  for (a in args) {
    if (is_ag_tensor(a) && isTRUE(a$device == "gpu")) return("gpu")
  }
  "cpu"
}

# Return dtype of result: prefer non-f32 dtype from inputs, else global default.
.ag_result_dtype <- function(...) {
  args <- list(...)
  for (a in args) {
    if (is_ag_tensor(a) && !is.null(a$dtype) && a$dtype != "f32") return(a$dtype)
  }
  if (length(args) > 0 && is_ag_tensor(args[[1L]]) && !is.null(args[[1L]]$dtype))
    return(args[[1L]]$dtype)
  .ag_device_state$dtype
}

# ============================================================================
# Gradient checker
# ============================================================================

#' Numerical gradient check (like torch.autograd.gradcheck)
#'
#' Compares analytical gradients (from \code{backward()}) with finite-difference
#' numerical gradients for all input tensors with \code{requires_grad = TRUE}.
#'
#' @param fn A function that takes a list of ag_tensor inputs and returns a
#'   scalar ag_tensor loss (must be used inside \code{with_grad_tape}).
#' @param inputs Named list of ag_tensor objects.  Only those with
#'   \code{requires_grad = TRUE} are checked.
#' @param eps Finite-difference step size (default 1e-5).
#' @param atol Absolute tolerance for pass/fail (default 1e-4).
#' @param verbose Print per-element comparison (default FALSE).
#' @param quiet Suppress per-parameter and overall status lines (default FALSE).
#'   Useful when calling from \code{testthat} tests to keep output clean.
#' @return Invisibly \code{TRUE} if all gradients match, \code{FALSE} otherwise.
#'   When \code{quiet = FALSE} (default), prints a summary report.
#' @export
#' @examples
#' \donttest{
#' W <- ag_param(matrix(runif(6), 2, 3))
#' x <- ag_tensor(matrix(runif(3), 3, 1))
#' ag_gradcheck(
#'   fn = function(ins) ag_mse_loss(ag_relu(ag_matmul(ins$W, ins$x)),
#'                                   matrix(0, 2, 1)),
#'   inputs = list(W = W, x = x)
#' )
#' }
ag_gradcheck <- function(fn, inputs, eps = 1e-5, atol = 1e-4, verbose = FALSE,
                          quiet = FALSE) {
  # ---- analytical gradients ----
  with_grad_tape({
    loss <- fn(inputs)
  })
  anal_grads_env <- backward(loss)

  all_ok <- TRUE
  results <- list()

  for (nm in names(inputs)) {
    inp <- inputs[[nm]]
    if (!is_ag_tensor(inp) || !isTRUE(inp$requires_grad)) next

    # Through the accessor: with resident gradients this is a device handle, and
    # gradcheck compares it against finite differences computed in R.
    anal_g <- .ag_as_matrix(get0(as.character(inp$id), envir = anal_grads_env))
    if (is.null(anal_g)) {
      if (!quiet) cat(sprintf("[gradcheck] '%s': no analytical gradient found\n", nm))
      all_ok <- FALSE
      next
    }

    # ---- numerical gradients (central differences) ----
    #
    # Read-modify-write on the input: each step perturbs one element and the
    # forward pass that follows must SEE that perturbation. Writing $data
    # directly would leave a resident tensor's device buffer holding the
    # unperturbed value, and fn() -- which reads via .ag_data() -- would then
    # difference two identical forwards, giving a numerical gradient of zero
    # that matches nothing. Silent, and it would look like a passing check.
    # Hence the explicit mutable path (inst/docs/ag_data_contract.md).
    base_val   <- .ag_data_mut(inp)
    x_flat     <- as.numeric(base_val)
    num_g      <- numeric(length(x_flat))
    inp_shape  <- dim(base_val)

    for (k in seq_along(x_flat)) {
      # +eps
      x_flat[k] <- x_flat[k] + eps
      .ag_data_set(inp, matrix(x_flat, inp_shape[1L], inp_shape[2L]))
      with_grad_tape({ lp <- fn(inputs) })
      f_plus <- as.numeric(.ag_data(lp))

      # -eps
      x_flat[k] <- x_flat[k] - 2 * eps
      .ag_data_set(inp, matrix(x_flat, inp_shape[1L], inp_shape[2L]))
      with_grad_tape({ lm <- fn(inputs) })
      f_minus <- as.numeric(.ag_data(lm))

      num_g[k]   <- (f_plus - f_minus) / (2 * eps)
      x_flat[k]  <- x_flat[k] + eps  # restore
    }
    .ag_data_set(inp, matrix(x_flat, inp_shape[1L], inp_shape[2L]))

    num_g_mat  <- matrix(num_g, nrow(anal_g), ncol(anal_g))
    max_err    <- max(abs(anal_g - num_g_mat))
    pass       <- max_err < atol

    if (!pass) all_ok <- FALSE

    if (!quiet) {
      cat(sprintf("[gradcheck] '%s': max_err = %.2e  %s\n",
                  nm, max_err, if (pass) "PASS" else "FAIL"))
    }

    if (verbose) {
      cat("  analytical:\n"); print(round(anal_g, 6))
      cat("  numerical:\n");  print(round(num_g_mat, 6))
    }

    results[[nm]] <- list(analytical = anal_g, numerical = num_g_mat,
                          max_err = max_err, pass = pass)
  }

  if (!quiet) cat(sprintf("[gradcheck] Overall: %s\n", if (all_ok) "PASS" else "FAIL"))
  invisible(all_ok)
}
