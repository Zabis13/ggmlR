# Package-level state
.ggmlr_state <- new.env(parent = emptyenv())

# Silence R CMD check NOTEs about rlang::expr() placeholders in parsnip::set_pred() args
utils::globalVariables(c("object", "new_data", "self", "super", "private"))

.register_mlr3 <- function(...) {
  # Ignore arguments: when invoked via setHook(packageEvent(..., "onLoad")),
  # R passes (pkgname, pkgpath) where pkgpath is a full filesystem path —
  # using it as a namespace name would crash asNamespace().
  if (!requireNamespace("mlr3",    quietly = TRUE) ||
      !requireNamespace("paradox", quietly = TRUE) ||
      !requireNamespace("R6",      quietly = TRUE)) {
    return(invisible(FALSE))
  }

  ns <- asNamespace("ggmlR")

  # Build R6 classes and store in package state (not namespace bindings).
  .ggmlr_state$LearnerClassifGGML <- .make_LearnerClassifGGML()
  .ggmlr_state$LearnerRegrGGML    <- .make_LearnerRegrGGML()

  # S3 methods for mlr3's marshal_model / unmarshal_model generics.
  registerS3method("marshal_model",   "classif_ggml_model",
                   get("marshal_model.classif_ggml_model", envir = ns),
                   envir = asNamespace("mlr3"))
  registerS3method("unmarshal_model", "classif_ggml_model_marshaled",
                   get("unmarshal_model.classif_ggml_model_marshaled", envir = ns),
                   envir = asNamespace("mlr3"))
  registerS3method("marshal_model",   "regr_ggml_model",
                   get("marshal_model.regr_ggml_model", envir = ns),
                   envir = asNamespace("mlr3"))
  registerS3method("unmarshal_model", "regr_ggml_model_marshaled",
                   get("unmarshal_model.regr_ggml_model_marshaled", envir = ns),
                   envir = asNamespace("mlr3"))

  # Register learners idempotently in mlr3's dictionary.
  learners <- utils::getFromNamespace("mlr_learners", ns = "mlr3")
  if (!learners$has("classif.ggml")) {
    learners$add("classif.ggml", .ggmlr_state$LearnerClassifGGML)
  }
  if (!learners$has("regr.ggml")) {
    learners$add("regr.ggml", .ggmlr_state$LearnerRegrGGML)
  }

  invisible(TRUE)
}

.register_parsnip <- function(...) {
  if (!requireNamespace("parsnip", quietly = TRUE)) return(invisible(FALSE))
  tryCatch(make_mlp_ggml(),
           error = function(e) {
             message("ggmlR: could not register parsnip engine (",
                     conditionMessage(e), ")")
           })
  # Separately, so a failure in one does not leave the other unregistered.
  tryCatch(make_linear_ggml(),
           error = function(e) {
             message("ggmlR: could not register the parsnip linear-model engines (",
                     conditionMessage(e), ")")
           })
  invisible(TRUE)
}

# mlr3pipelines PipeOps (preprocessing steps, R/preproc_*.R): built lazily, as
# they inherit from a Suggests package, and added to mlr_pipeops idempotently.
.register_mlr3pipelines <- function(...) {
  if (!requireNamespace("mlr3pipelines", quietly = TRUE) ||
      !requireNamespace("paradox", quietly = TRUE) ||
      !requireNamespace("R6", quietly = TRUE)) {
    return(invisible(FALSE))
  }
  tryCatch({
    .ggmlr_state$PipeOpGGMLPCA <- .make_PipeOpGGMLPCA()
    pipeops <- utils::getFromNamespace("mlr_pipeops", ns = "mlr3pipelines")
    if (!pipeops$has("ggml_pca")) pipeops$add("ggml_pca", .ggmlr_state$PipeOpGGMLPCA)
    .ggmlr_state$PipeOpGGMLEmbed <- .make_PipeOpGGMLEmbed()
    if (!pipeops$has("ggml_embed"))
      pipeops$add("ggml_embed", .ggmlr_state$PipeOpGGMLEmbed)
    .ggmlr_state$PipeOpGGMLUMAP <- .make_PipeOpGGMLUMAP()
    if (!pipeops$has("ggml_umap"))
      pipeops$add("ggml_umap", .ggmlr_state$PipeOpGGMLUMAP)
  }, error = function(e) {
    message("ggmlR: could not register the mlr3pipelines PipeOps (",
            conditionMessage(e), ")")
  })
  invisible(TRUE)
}

# Drain after native calls, including errors. Use the base primitive here
# and in the wake handler to avoid recursing through our namespace wrapper.
.Call <- function(...) {
  on.exit(base::.Call(R_ggml_log_drain))
  base::.Call(...)
}

.log_watch <- new.env(parent = emptyenv())
.watch_logs <- function(fd) {
  .log_watch$cancel <- later::later_fd(function(...) {
    if (!isTRUE(.log_watch$active)) return(invisible(NULL))
    on.exit(if (isTRUE(.log_watch$active)) .watch_logs(fd))
    base::.Call(R_ggml_log_drain)
  }, readfds = fd, loop = later::global_loop())
}

.stop_logs <- function() {
  .log_watch$active <- FALSE
  if (is.function(.log_watch$cancel)) .log_watch$cancel()
  .log_watch$cancel <- NULL
  base::.Call(R_ggml_log_close)
}

.onLoad <- function(libname, pkgname) {
  fd <- base::.Call(R_ggml_log_open)
  on.exit(.stop_logs())
  .log_watch$active <- TRUE
  .watch_logs(fd)
  # Redirect GGML log messages through R's logging system.
  # The R callback suppresses DEBUG-level messages (scheduler realloc,
  # graph allocation internals) while forwarding INFO/WARN/ERROR.
  ggml_log_set_r()
  ggml_set_abort_callback_r()

  # Opt-in tracing of ag_tensor$data reads (diagnostics only, see R/ag_trace.R).
  if (identical(Sys.getenv("GGMLR_AG_TRACE_DATA"), "1")) ag_trace_data(TRUE)

  # Graph backward: computes backward() as a single ggml graph instead of one R
  # closure per tape node. ON by default since resident weights made it the
  # faster path (1.17-2.67x on four of five shapes; R/ag_backward_graph.R has
  # the numbers and the history). A tape with any uncovered op falls back
  # wholesale, so gradients are unchanged either way.
  #
  # The variable now switches it OFF -- "0" for the closure path -- and still
  # accepts "1" so anything that used it to opt in keeps working.
  bwd_env <- Sys.getenv("GGMLR_AG_BACKWARD_GRAPH")
  if (identical(bwd_env, "1")) ag_backward_graph(TRUE)
  if (identical(bwd_env, "0")) ag_backward_graph(FALSE)

  # Per-stage timings for the graph backward (diagnostics only).
  if (identical(Sys.getenv("GGMLR_AG_BWD_PROF"), "1")) ag_backward_profile(TRUE)

  # Track whether backend message has been shown
  .ggmlr_state$backend_msg_shown <- FALSE

  # mlr3 / parsnip integration.
  # If already loaded: register immediately.
  # Otherwise: setHook fires when the package loads or attaches later.
  # .register_mlr3() / .register_parsnip() each guard with requireNamespace()
  # internally, so stale hook invocations are safe.
  if (isNamespaceLoaded("mlr3"))    .register_mlr3()
  if (isNamespaceLoaded("parsnip")) .register_parsnip()
  if (isNamespaceLoaded("mlr3pipelines")) .register_mlr3pipelines()

  setHook(packageEvent("mlr3",    "onLoad"), function(...) .register_mlr3())
  setHook(packageEvent("mlr3",    "attach"), function(...) .register_mlr3())
  setHook(packageEvent("parsnip", "onLoad"), function(...) .register_parsnip())
  setHook(packageEvent("parsnip", "attach"), function(...) .register_parsnip())
  setHook(packageEvent("mlr3pipelines", "onLoad"),
          function(...) .register_mlr3pipelines())
  setHook(packageEvent("mlr3pipelines", "attach"),
          function(...) .register_mlr3pipelines())
  on.exit(NULL) # Keep the watch until namespace unload.
}

.onUnload <- function(libpath) {
  on.exit(.stop_logs())
  if (requireNamespace("mlr3", quietly = TRUE)) {
    learners <- utils::getFromNamespace("mlr_learners", ns = "mlr3")
    if (learners$has("classif.ggml")) learners$remove("classif.ggml")
    if (learners$has("regr.ggml"))    learners$remove("regr.ggml")
  }
  if (isNamespaceLoaded("mlr3pipelines")) {
    pipeops <- utils::getFromNamespace("mlr_pipeops", ns = "mlr3pipelines")
    if (pipeops$has("ggml_pca")) pipeops$remove("ggml_pca")
    if (pipeops$has("ggml_embed")) pipeops$remove("ggml_embed")
    if (pipeops$has("ggml_umap")) pipeops$remove("ggml_umap")
  }

  # Free the process-lifetime meta buffer-type cache while the DLL is still
  # loaded, so valgrind doesn't report its contexts as leaked at exit.
  try(.Call("R_ggml_backend_meta_free_cached_bufts", PACKAGE = "ggmlR"),
      silent = TRUE)
}
