#!/usr/bin/env Rscript
# Run from the repository root in a fresh R process:
# Rscript --vanilla inst/scripts/diag_ag_buffer_gc.R [probe|original|torture|vram]
# Only process-local namespace bindings change. No package rebuild is needed.
suppressPackageStartupMessages(library(ggmlR))
ns <- asNamespace("ggmlR")
if (!ggml_vulkan_available() || ggml_vulkan_device_count() < 1L)
  stop("A Vulkan device is required.")
cat("ggmlR", as.character(packageVersion("ggmlR")), find.package("ggmlR"), "\n")

p <- new.env(parent = emptyenv())
p$active <- FALSE
p$bn <- character()
p$finalized <- new.env(parent = emptyenv())
p$released <- new.env(parent = emptyenv())
reg <- ns$.ag_buffer_reg

count <- function(tab, id) if (is.null(tab[[id]])) 0L else tab[[id]]
record <- function(event, core) {
  state <- if (isTRUE(core$freed)) "freed" else if (!is.null(core$ptr)) "device" else
    if (!is.null(core$data)) "host" else "empty"
  cat(sprintf("%-18s id=%s bn=%s rescue=%s state=%s gen=%s\n",
              event, core$id, core$id %in% p$bn, p$active, state, core$gen))
}

# Register the actual stats buffer, including when called from sd_build().
make_bn <- function(...) {
  model <- ggmlR::ag_batch_norm(...)
  stopifnot(inherits(model$stats, "ag_buffer"))
  core <- model$stats$core
  p$bn <- c(p$bn, core$id)
  record("batch-norm", core)
  model
}

checkpoint <- function(core, point) {
  if (p$point != point && p$point != "control") return()
  p$hits <- c(p$hits, point)
  record(paste0("gc-", point), core)
  if (p$point == point) p$owner <- NULL
  invisible(gc())
  record("after-gc", core)
  if (core$freed) p$premature <- TRUE
}

# Exercise a single small download under full GC torture.
torture_read <- function(read, core, offset, k) {
  on.exit(gctorture(FALSE))
  gctorture(TRUE)
  read(core, offset, k)
}

# Sample all Vulkan devices because ag_device selects the best backend.
free_mib <- function() {
  vapply(seq_len(ggml_vulkan_device_count()) - 1L, function(i)
    ggml_vulkan_device_memory(i)[["free"]] / 2^20, numeric(1))
}
memory_report <- function(label, baseline) {
  now <- free_mib()
  cat(sprintf("VRAM %s GPU%d free=%.2f MiB change=%+.2f MiB\n",
              label, seq_along(now) - 1L, now, now - baseline), sep = "")
}

probe_case <- function(bn, point, torture = FALSE) {
  cat("\n---", if (bn) "BatchNorm" else "buffer", point, "---\n")
  ag_device("gpu")
  p$point <- point
  p$hits <- character()
  p$premature <- p$bad <- FALSE
  p$torture <- torture
  p$owner <- if (bn) make_bn(8L) else ag_buffer(8L, 2L)
  core <- if (bn) p$owner$stats$core else p$owner$core
  p$id <- core$id
  stopifnot(identical(p$id %in% p$bn, bn), !is.null(core$ptr),
            core$capacity == 2L, identical(reg$items[[p$id]], core))
  expected <- if (bn) cbind(rep(0, 8), rep(1, 8)) else matrix(as.double(1:16), 8)
  if (!bn) ag_buffer_write(p$owner, expected, 0L)
  err <- tryCatch({ ag_device("cpu"); NULL }, error = conditionMessage)
  record("switch-exit", core)
  stopifnot(!ns$.ag_buffer_pinned(core))
  if (!is.null(err)) cat("Switch error:", err, "\n")
  if (point == "retry") {
    stopifnot(!is.null(err), grepl("injected read failure", err, fixed = TRUE),
              !core$freed, !is.null(core$ptr), is.null(core$data),
              identical(reg$items[[p$id]], core), count(p$released, p$id) == 0L)
    stopifnot(!ns$.ag_buffer_pinned(core))
    p$point <- "retrying"
    ag_device("cpu")
    err <- NULL
  } else if (point == "control") {
    stopifnot(identical(p$hits, c("start", "middle", "end")))
  } else stopifnot(identical(p$hits, point))

  if (!is.null(err)) {
    if (!p$bad || !grepl("Invalid tensor pointer", err, fixed = TRUE)) stop(err)
    ag_device("cpu")
  } else if (!p$premature && !core$freed) {
    stopifnot(is.null(core$ptr), identical(core$data, expected))
  } else if (point %in% c("control", "retry")) {
    stop("A live owner lost its buffer")
  }
  memory_report("after-switch", p$baseline)
  p$owner <- NULL
  invisible(gc())
  invisible(gc())
  memory_report("after-gc", p$baseline)
  nf <- count(p$finalized, p$id)
  nr <- count(p$released, p$id)
  cat(sprintf("id=%s finalizers=%d device-releases=%d items=%d orphans=%d\n",
              p$id, nf, nr, length(reg$items), length(reg$orphans)))
  stopifnot(nf == 1L, nr == 1L, core$freed, is.null(core$ptr),
            is.null(core$bbuf), is.null(core$ctx),
            !length(reg$items), !length(reg$orphans))
  if (!is.null(core$data)) cat("Host data retained on a released core\n")
  result <- if (p$bad) "READ AFTER RELEASE" else if (p$premature)
    "RELEASE DURING TRANSFER" else "OK"
  cat("Result:", result, "\n")
  result
}

run <- function(mode) {
  if (mode == "vram") return(vram_cycles())
  old <- list()
  replace_binding <- function(name, value) {
    old[[name]] <<- get(name, ns, inherits = FALSE)
    utils::assignInNamespace(name, value, ns = ns)
  }
  on.exit({
    for (name in rev(names(old))) utils::assignInNamespace(name, old[[name]], ns = ns)
  })

  # Ordinary wrappers also run when R suppresses trace() during finalization.
  replace_binding(".ag_buffer_collect", function(core) {
    p$finalized[[core$id]] <- count(p$finalized, core$id) + 1L
    record("finalizer", core)
    on.exit(record("finalizer-exit", core))
    old$.ag_buffer_collect(core)
  })
  replace_binding(".ag_buffer_free_device", function(core, ...) {
    allocated <- !is.null(core$bbuf)
    old$.ag_buffer_free_device(core, ...)
    if (allocated && is.null(core$bbuf)) {
      p$released[[core$id]] <- count(p$released, core$id) + 1L
      record("device-release", core)
    }
    invisible(core)
  })
  replace_binding(".ag_buffer_rescue_all", function() {
    p$active <- TRUE
    on.exit(p$active <- FALSE)
    old$.ag_buffer_rescue_all()
  })
  replace_binding(".ag_buffer_download", function(core, col_offset, k) {
    target <- p$active && identical(core$id, p$id)
    if (target) {
      stopifnot(ns$.ag_buffer_pinned(core))
      stopifnot(k == 1L)
      checkpoint(core, if (col_offset == 0L) "start" else "middle")
      if (p$point == "retry" && col_offset == 1L) stop("injected read failure")
    }
    if (p$active) {
      record(paste0("read-col-", col_offset), core)
      if (core$freed) {
        p$bad <- TRUE
        cat("READ AFTER RELEASE id=", core$id, "\n", sep = "")
      }
    }
    value <- if (target && p$torture && col_offset == 1L)
      torture_read(old$.ag_buffer_download, core, col_offset, k)
    else old$.ag_buffer_download(core, col_offset, k)
    if (target && col_offset == 1L) checkpoint(core, "end")
    value
  })

  if (mode == "original") {
    library(testthat)
    local_edition(3)
    ag_batch_norm <- make_bn
    source("tests/testthat/test-ag-state-dict.R", local = TRUE)
    return(invisible(NULL))
  }

  # Two real reads. Drop the owner before the first, between reads, or
  # immediately after the last read, before the host matrix is committed.
  replace_binding(".ag_buffer_chunk_elems", 8L)
  ag_device("gpu")
  ag_device("cpu")
  invisible(gc())
  p$baseline <- free_mib()
  cat("Baseline free MiB:", p$baseline, "\n")
  if (mode == "torture") {
    probe_case(TRUE, "middle", TRUE)
  } else {
    results <- character()
    for (bn in c(FALSE, TRUE)) {
      for (point in c("control", "start", "middle", "end", "retry")) {
        label <- paste(if (bn) "BN" else "plain", point)
        results[label] <- probe_case(bn, point)
      }
    }
    cat("\nSummary\n")
    for (label in names(results)) cat(sprintf("%-16s %s\n", label, results[[label]]))
  }
  memory_report("final", p$baseline)
  invisible(NULL)
}

# Compare like-for-like CPU checkpoints after backend teardown and GC.
# The Vulkan budget includes other processes. Report the full trend and the
# exact per-buffer bookkeeping separately. Do not shut Vulkan down mid-run.
vram_cycles <- function() {
  cycle <- function() {
    ag_device("gpu")
    buf <- ag_buffer(1024L, 256L)  # 1 MiB
    core <- buf$core
    ag_buffer_write(buf, matrix(rep(1, 1024), 1024L), 255L)
    ag_device("cpu")
    stopifnot(!ns$.ag_buffer_pinned(core), is.null(core$ptr),
              is.null(core$bbuf), is.null(core$ctx),
              all(core$data[, 256L] == 1))
    buf <- NULL
    invisible(gc())
    stopifnot(core$freed, !length(reg$items), !length(reg$orphans))
  }
  sample_free <- function() {
    readings <- replicate(3L, { Sys.sleep(0.05); free_mib() }, simplify = FALSE)
    apply(do.call(cbind, readings), 1L, median)
  }
  ag_device("cpu")
  invisible(gc())
  initial <- sample_free()
  cat("Initial free MiB:", initial, "\n")
  for (i in seq_len(5L)) cycle()
  warm <- sample_free()
  cat("After warm-up free MiB:", warm, "\n")
  steps <- seq(0L, 100L, 10L)
  used <- matrix(0, length(steps), length(warm))
  for (i in seq_len(100L)) {
    cycle()
    if (i %% 10L == 0L) {
      now <- sample_free()
      used[match(i, steps), ] <- warm - now
      cat(sprintf("cycle=%3d GPU%d free=%.2f MiB used-vs-warm=%+.2f MiB\n",
                  i, seq_along(now) - 1L, now, warm - now), sep = "")
    }
  }
  slope <- apply(used, 2L, function(x) cov(steps, x) / var(steps))
  cat(sprintf("GPU%d growth after warm-up=%+.2f MiB slope=%+.4f MiB/cycle\n",
              seq_along(warm) - 1L, used[length(steps), ], slope), sep = "")
  invisible(NULL)
}

args <- commandArgs(trailingOnly = TRUE)
run(match.arg(if (length(args)) args[[1L]] else "probe",
              c("probe", "original", "torture", "vram")))
