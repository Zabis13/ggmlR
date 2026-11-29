# Probe: how long a dependency chain can ggml_build_forward_expand take before
# the recursive ggml_visit_parents_graph overflows the C stack?
#
# Each N runs in its own Rscript child, because an overflow is a segfault
# (exit 139), not an R error. Only the graph is built (no_alloc context, no
# compute, no GPU): the chain is x -> scale -> scale -> ... (N nodes), built
# through the same internal path the autograd engine uses (.ag_graph_build).
#
# Usage: Rscript inst/scripts/probe_graph_visit_depth.R
# Output: printed table (N, exit status, seconds, nodes in graph)

Ns <- c(1e4, 3e4, 1e5, 3e5, 1e6)

child <- '
suppressMessages(library(ggmlR))
N <- as.integer(commandArgs(trailingOnly = TRUE)[[1]])
ctx <- ggml_init(N * ggml_tensor_overhead() + 16 * 1024 * 1024, no_alloc = TRUE)
y <- ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4L)
for (i in seq_len(N)) y <- ggml_scale(ctx, y, 1.0)
g <- ggmlR:::.ag_graph_build(list(y), "depth probe")
cat("NODES", ggml_graph_n_nodes(g$graph), "\\n")
ggml_free(g$ctx); ggml_free(ctx)
'
child_file <- tempfile(fileext = ".R")
writeLines(child, child_file)

cat(sprintf("C stack limit (ulimit -s): %s KB\n",
            system("ulimit -s", intern = TRUE)))
res <- data.frame()
for (N in Ns) {
  t0 <- Sys.time()
  out <- suppressWarnings(system2("Rscript", c(child_file, format(N, scientific = FALSE)),
                                  stdout = TRUE, stderr = TRUE))
  st <- attr(out, "status"); if (is.null(st)) st <- 0L
  nodes <- sub("^NODES ([0-9]+).*", "\\1", grep("^NODES", out, value = TRUE))
  res <- rbind(res, data.frame(N = format(N, scientific = FALSE), status = st,
                               sec = round(as.numeric(Sys.time() - t0, units = "secs"), 1),
                               nodes = if (length(nodes)) nodes else NA))
  cat(sprintf("N=%s status=%d\n", format(N, scientific = FALSE), st))
  if (st != 0L) cat(paste("   ", tail(out, 5)), sep = "\n")
}
print(res, row.names = FALSE)
