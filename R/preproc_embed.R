# Supervised embeddings as a preprocessing step (stage 4 of the parsnip / mlr3
# extension): recipes::step_ggml_embed() and the mlr3pipelines PipeOp
# "ggml_embed", on one internal implementation.
#
# Training (prep / PipeOp train) fits an MLP of the selected predictors on the
# outcome with the tabular core (.ggmlr_tab_fit -- factor predictors become
# entity embeddings there); applying it (bake / predict) returns the
# activations of one layer, by default the last hidden one (ggml_embed()).
# The outcome is only needed for training, never for new data.
#
# Leakage. Embeddings of the rows the MLP was trained on carry more information
# about the outcome than embeddings of new rows, so a model fitted after the
# step can over-rate them. The defaults limit this -- early stopping on a
# validation split, dropout, weight decay -- and the docs say so; out-of-fold
# embeddings for the training rows are a later option (TODO).
#
# Serialization. A fitted ggml model holds external pointers that do not
# survive saveRDS(). The state keeps the model marshaled (ggml_marshal_model,
# plain R data) plus a live copy in a cache environment tagged with this
# session; after readRDS() (or in another process) the tag no longer matches
# and the model is rebuilt from the marshaled copy on first use.

# One per session: identical() on environments compares identity, and a
# deserialized copy is a different environment.
.ggmlr_session <- new.env(parent = emptyenv())

# ---- shared core -------------------------------------------------------------

.ggmlr_embed_step_defaults <- list(
  hidden_units = c(32L, 8L), layer = NULL, epochs = 50L, dropout = 0.2,
  learn_rate = 0.01, weight_decay = 1e-4, batch_size = 32L,
  validation_split = 0.2, patience = 5L, embed_dim_max = 50L,
  backend = "auto", seed = NULL
)

#' Fit the embedding MLP
#' @param x data.frame of predictors (numeric / logical / factor / character).
#' @param y outcome: factor / character (classification) or numeric (regression).
#' @param opts list, entries of .ggmlr_embed_step_defaults.
#' @return state: list(meta, payload, layer, width, n_train, cache)
#' @noRd
.ggmlr_embed_fit <- function(x, y, opts) {
  for (nm in names(.ggmlr_embed_step_defaults))
    if (is.null(opts[[nm]])) opts[nm] <- list(.ggmlr_embed_step_defaults[[nm]])
  if (is.null(y)) stop("the embedding step needs an outcome to train on", call. = FALSE)
  if (anyNA(y)) stop("the outcome has missing values", call. = FALSE)
  mode <- if (is.numeric(y)) "regression" else "classification"
  x <- as.data.frame(x)
  # The validation split takes rows from the end: too few rows -> no split.
  vs <- if (nrow(x) * opts[["validation_split"]] >= 2) opts[["validation_split"]] else 0
  spec <- list(hidden_layers = as.integer(opts[["hidden_units"]]),
               epochs = opts[["epochs"]], dropout = opts[["dropout"]],
               learning_rate = opts[["learn_rate"]],
               weight_decay = opts[["weight_decay"]],
               batch_size = opts[["batch_size"]], validation_split = vs,
               patience = if (vs > 0) opts[["patience"]],
               embed_dim_max = opts[["embed_dim_max"]],
               backend = opts[["backend"]], seed = opts[["seed"]])
  if (!length(spec$hidden_layers))
    stop("'hidden_units' must give at least one hidden layer", call. = FALSE)
  fit <- .ggmlr_tab_fit(x, if (mode == "regression") as.double(y) else y,
                        mode = mode, spec = spec, label = "ggml embedding step")
  emb <- .ggmlr_tab_embed(fit, x[seq_len(min(2L, nrow(x))), , drop = FALSE],
                          layer = opts[["layer"]])
  meta <- fit; meta$model <- NULL
  cache <- new.env(parent = emptyenv())
  cache$owner <- .ggmlr_session
  cache$fit   <- fit
  list(meta = meta, payload = ggml_marshal_model(fit$model),
       layer = opts[["layer"]], width = ncol(emb), n_train = nrow(x),
       mode = mode, cache = cache)
}

# The live fitted object: the cached one in this session, else rebuilt.
.ggmlr_embed_live <- function(state) {
  cache <- state$cache
  if (is.environment(cache) && identical(cache$owner, .ggmlr_session) &&
      !is.null(cache$fit))
    return(cache$fit)
  fit <- state$meta
  fit$model <- ggml_unmarshal_model(state$payload)
  if (is.environment(cache)) {
    cache$owner <- .ggmlr_session
    cache$fit   <- fit
  }
  fit
}

#' Embeddings of new rows with a fitted state
#' @noRd
.ggmlr_embed_apply <- function(state, new_data, prefix = "EMB") {
  e <- .ggmlr_tab_embed(.ggmlr_embed_live(state), as.data.frame(new_data),
                        layer = state$layer)
  colnames(e) <- paste0(prefix, seq_len(ncol(e)))
  e
}

# ---- recipes step --------------------------------------------------------------

#' Supervised Neural Embeddings (recipes step)
#'
#' \code{step_ggml_embed()} creates a specification of a recipe step that
#' trains a small neural network (MLP) of the selected predictors on the
#' outcome, and replaces those predictors by the activations of one of its
#' layers -- by default the last hidden layer. Factor and character predictors
#' are handled inside the network as entity embeddings. Training runs on the
#' Vulkan GPU when one is available (\code{backend = "auto"}).
#'
#' @param recipe A recipe object.
#' @param ... Selector functions choosing the predictors to embed.
#' @param outcome The outcome column to train on, as \code{dplyr::vars(y)} or
#'   \code{rlang::quos(y)}. \code{NULL} (default): the recipe's single outcome.
#' @param role Role of the new columns.
#' @param trained Logical, set by \code{prep()}.
#' @param hidden_units Widths of the hidden layers; the last one is the
#'   number of embedding columns (tunable).
#' @param layer Which layer to return (name as in \code{tidy()} of the network,
#'   or row number); \code{NULL} = the last hidden layer.
#' @param epochs,dropout,learn_rate,weight_decay,batch_size Training settings
#'   (\code{epochs}, \code{dropout}, \code{learn_rate} tunable).
#' @param validation_split,patience Early stopping: \code{patience} epochs
#'   without improvement of the loss on a \code{validation_split} share of the
#'   training rows (no split when that share is under 2 rows).
#' @param embed_dim_max Largest entity-embedding size of a factor predictor.
#' @param backend \code{"auto"} (GPU if available), \code{"vulkan"} or \code{"cpu"}.
#' @param seed Seed of weight initialisation and training; fixed when the step
#'   is created, so \code{prep()} is reproducible.
#' @param prefix Prefix of the new column names (\code{EMB1}, \code{EMB2}, ...).
#' @param keep_original_cols Keep the selected columns next to the embeddings.
#' @param res The fitted state (set by \code{prep()}).
#' @param columns The selected column names (set by \code{prep()}).
#' @param skip,id Standard recipes step arguments.
#' @return An updated recipe.
#' @details
#' \strong{Leakage.} The network is trained on the rows the recipe is prepped
#' on. Embeddings of those rows carry more information about the outcome than
#' embeddings of new rows, so a model fitted after this step can over-rate
#' them. Early stopping on a validation split, dropout and weight decay are on
#' by default to limit this; inside a workflow the recipe is prepped on each
#' resample's analysis set only, so resampled estimates stay honest.
#'
#' \strong{New data} need only the selected predictors, not the outcome.
#' Factor levels not seen in training map to the network's "unknown" row.
#'
#' \strong{Saving.} The prepped step keeps the network in serialized form, so
#' a prepped recipe can be saved with \code{saveRDS()}; after loading, the
#' network is rebuilt on first use.
#' @export
#' @examples
#' \donttest{
#' if (requireNamespace("recipes", quietly = TRUE)) {
#'   rec <- recipes::recipe(mpg ~ ., data = mtcars) |>
#'     step_ggml_embed(recipes::all_numeric_predictors(),
#'                     hidden_units = c(16, 4), epochs = 20, backend = "cpu")
#'   head(recipes::bake(recipes::prep(rec), new_data = NULL))
#' }
#' }
step_ggml_embed <- function(recipe, ..., outcome = NULL, role = "predictor",
                            trained = FALSE, hidden_units = c(32L, 8L),
                            layer = NULL, epochs = 50L, dropout = 0.2,
                            learn_rate = 0.01, weight_decay = 1e-4,
                            batch_size = 32L, validation_split = 0.2,
                            patience = 5L, embed_dim_max = 50L,
                            backend = "auto", seed = sample.int(10^5, 1),
                            prefix = "EMB", keep_original_cols = FALSE,
                            res = NULL, columns = NULL, skip = FALSE,
                            id = NULL) {
  if (!requireNamespace("recipes", quietly = TRUE))
    stop("step_ggml_embed() needs the 'recipes' package.", call. = FALSE)
  recipes::add_step(recipe, .step_ggml_embed_new(
    terms = rlang::enquos(...), outcome = outcome, role = role,
    trained = trained, hidden_units = hidden_units, layer = layer,
    epochs = epochs, dropout = dropout, learn_rate = learn_rate,
    weight_decay = weight_decay, batch_size = batch_size,
    validation_split = validation_split, patience = patience,
    embed_dim_max = embed_dim_max, backend = backend, seed = seed,
    prefix = prefix, keep_original_cols = keep_original_cols, res = res,
    columns = columns, skip = skip,
    id = id %||% recipes::rand_id("ggml_embed")))
}

.step_ggml_embed_new <- function(terms, outcome, role, trained, hidden_units,
                                 layer, epochs, dropout, learn_rate,
                                 weight_decay, batch_size, validation_split,
                                 patience, embed_dim_max, backend, seed,
                                 prefix, keep_original_cols, res, columns,
                                 skip, id) {
  recipes::step(subclass = "ggml_embed", terms = terms, outcome = outcome,
                role = role, trained = trained, hidden_units = hidden_units,
                layer = layer, epochs = epochs, dropout = dropout,
                learn_rate = learn_rate, weight_decay = weight_decay,
                batch_size = batch_size, validation_split = validation_split,
                patience = patience, embed_dim_max = embed_dim_max,
                backend = backend, seed = seed, prefix = prefix,
                keep_original_cols = keep_original_cols, res = res,
                columns = columns, skip = skip, id = id)
}

.step_ggml_embed_opts <- function(x)
  x[names(.ggmlr_embed_step_defaults)]

#' @exportS3Method recipes::prep
prep.step_ggml_embed <- function(x, training, info = NULL, ...) {
  cols <- recipes::recipes_eval_select(x$terms, training, info)
  out_col <- if (is.null(x$outcome)) {
    oc <- info$variable[info$role == "outcome"]
    if (length(oc) != 1L)
      stop("step_ggml_embed(): the recipe has ", length(oc), " outcomes; ",
           "name the one to train on with `outcome = dplyr::vars(...)` or `rlang::quos(...)`", call. = FALSE)
    oc
  } else {
    recipes::recipes_eval_select(x$outcome, training, info)
  }
  if (length(out_col) != 1L)
    stop("step_ggml_embed(): `outcome` must select exactly one column", call. = FALSE)
  cols <- setdiff(cols, out_col)
  res <- if (length(cols))
    .ggmlr_embed_fit(training[, cols, drop = FALSE], training[[out_col]],
                     .step_ggml_embed_opts(x))
  .step_ggml_embed_new(
    terms = x$terms, outcome = x$outcome, role = x$role, trained = TRUE,
    hidden_units = x$hidden_units, layer = x$layer, epochs = x$epochs,
    dropout = x$dropout, learn_rate = x$learn_rate,
    weight_decay = x$weight_decay, batch_size = x$batch_size,
    validation_split = x$validation_split, patience = x$patience,
    embed_dim_max = x$embed_dim_max, backend = x$backend, seed = x$seed,
    prefix = x$prefix, keep_original_cols = x$keep_original_cols, res = res,
    columns = unname(cols), skip = x$skip, id = x$id)
}

#' @exportS3Method recipes::bake
bake.step_ggml_embed <- function(object, new_data, ...) {
  cols <- object$columns
  recipes::check_new_data(cols, object, new_data)
  if (!length(cols)) return(new_data)
  e <- tibble::as_tibble(.ggmlr_embed_apply(object$res, new_data[, cols, drop = FALSE],
                                            prefix = object$prefix))
  e <- recipes::check_name(e, new_data, object)
  new_data <- tibble::as_tibble(cbind(new_data, e))
  recipes::remove_original_cols(new_data, object, cols)
}

#' @export
print.step_ggml_embed <- function(x, width = max(20, options()$width - 35), ...) {
  recipes::print_step(x$columns, x$terms, x$trained,
                      title = "Neural embedding (ggml) of ", width = width)
  invisible(x)
}

#' @exportS3Method generics::tidy
tidy.step_ggml_embed <- function(x, ...) {
  terms <- if (recipes::is_trained(x)) x$columns else recipes::sel2char(x$terms)
  tibble::tibble(terms = terms,
                 width = if (recipes::is_trained(x) && !is.null(x$res))
                   as.integer(x$res$width) else NA_integer_,
                 id = x$id)
}

#' @exportS3Method generics::tunable
tunable.step_ggml_embed <- function(x, ...) {
  tibble::tibble(
    name = c("hidden_units", "epochs", "dropout", "learn_rate"),
    call_info = list(list(pkg = "dials", fun = "hidden_units", range = c(2L, 32L)),
                     list(pkg = "dials", fun = "epochs", range = c(10L, 200L)),
                     list(pkg = "dials", fun = "dropout"),
                     list(pkg = "dials", fun = "learn_rate", range = c(-4, -1))),
    source = "recipe", component = "step_ggml_embed", component_id = x$id)
}

#' @exportS3Method generics::required_pkgs
required_pkgs.step_ggml_embed <- function(x, ...) "ggmlR"

# ---- mlr3pipelines PipeOp ---------------------------------------------------------

# Registered as "ggml_embed" by .register_mlr3pipelines() (R/zzz.R).
# Supervised: trains on the task's target; predict needs only the features.
.make_PipeOpGGMLEmbed <- function() R6::R6Class(
  "PipeOpGGMLEmbed",
  inherit = mlr3pipelines::PipeOpTaskPreproc,
  public = list(
    initialize = function(id = "ggml_embed", param_vals = list()) {
      p <- paradox::ps(
        hidden_units     = paradox::p_uty(default = c(32L, 8L), tags = "train"),
        layer            = paradox::p_uty(default = NULL, tags = "train"),
        epochs           = paradox::p_int(lower = 1L, default = 50L, tags = "train"),
        dropout          = paradox::p_dbl(lower = 0, upper = 1 - 1e-8, default = 0.2,
                                          tags = "train"),
        learn_rate       = paradox::p_dbl(lower = 1e-8, default = 0.01, tags = "train"),
        weight_decay     = paradox::p_dbl(lower = 0, upper = 1, default = 1e-4,
                                          tags = "train"),
        batch_size       = paradox::p_int(lower = 1L, default = 32L, tags = "train"),
        validation_split = paradox::p_dbl(lower = 0, upper = 1 - 1e-8, default = 0.2,
                                          tags = "train"),
        patience         = paradox::p_int(lower = 1L, default = 5L, tags = "train"),
        embed_dim_max    = paradox::p_int(lower = 1L, default = 50L, tags = "train"),
        backend          = paradox::p_fct(c("auto", "vulkan", "cpu"), default = "auto",
                                          tags = "train"),
        seed             = paradox::p_int(tags = "train")
      )
      super$initialize(id, param_set = p, param_vals = param_vals,
                       feature_types = c("numeric", "integer", "logical",
                                         "factor", "ordered", "character"))
    }
  ),
  private = list(
    .train_dt = function(dt, levels, target) {
      st <- .ggmlr_embed_fit(as.data.frame(dt), target,
                             self$param_set$get_values(tags = "train"))
      self$state <- st
      .ggmlr_embed_apply(st, dt)
    },
    .predict_dt = function(dt, levels) .ggmlr_embed_apply(self$state, dt)
  )
)
