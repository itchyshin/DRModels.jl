# Whole-fit time of the same REML models in drmTMB (R), on the data written by the two Julia timing
# scripts when AIREML_DATA is set (#2065). Fastest of `repeats` fits per data set, after one warm-up fit.
#   Rscript bench/aireml_drmtmb_speed.R out.csv <data dir> <library holding drmTMB> <case> <repeats>
a <- commandArgs(TRUE); suppressPackageStartupMessages({library(drmTMB, lib.loc = a[3]); library(ape)})
stopifnot(packageVersion("drmTMB") >= "0.9.0")
case <- a[4]; out <- NULL; first <- TRUE
for (k in 1:10) {
  f <- file.path(a[2], paste0(case, "_", k)); if (!file.exists(paste0(f, ".csv"))) next
  d <- read.csv(paste0(f, ".csv")); two <- "y2" %in% names(d); tree <- K <- NULL
  if (file.exists(paste0(f, ".nwk"))) tree <- read.tree(paste0(f, ".nwk")) else {
    K <- as.matrix(read.csv(paste0(f, "_K.csv"), header = FALSE)); K <- (K + t(K)) / 2
    dimnames(K) <- list(seq_len(nrow(K)), seq_len(nrow(K)))
  }
  d$id <- factor(d$id, levels = if (is.null(tree)) rownames(K) else tree$tip.label)
  xs <- paste(grep("^x", names(d), value = TRUE), collapse = " + "); bar <- if (two) "1 | p | id" else "1 | id"
  term <- if (is.null(tree)) "relmat(%s, K = K)" else "phylo(%s, tree = tree)"
  fm <- function(y) as.formula(paste(y, "~", xs, "+", sprintf(term, bar)))
  b <- if (two) do.call(bf, list(mu1 = fm("y1"), mu2 = fm("y2"), sigma1 = ~1, sigma2 = ~1, rho12 = ~1)) else do.call(bf, list(fm("y"), sigma = ~1))
  one <- function() {
    t <- system.time(fit <- suppressWarnings(drmTMB(b, family = if (two) biv_gaussian() else gaussian(), data = d, REML = TRUE)))
    list(t[["elapsed"]], fit)
  }
  if (first) { one(); first <- FALSE }
  r <- lapply(seq_len(as.integer(a[5])), function(i) one()); fit <- r[[1]][[2]]
  out <- rbind(out, data.frame(case, dataset = k, drmtmb_s = min(sapply(r, `[[`, 1)), loglik = format(as.numeric(logLik(fit)), digits = 15), code = fit$opt$convergence))
  write.csv(out, a[1], row.names = FALSE, quote = FALSE)
}
