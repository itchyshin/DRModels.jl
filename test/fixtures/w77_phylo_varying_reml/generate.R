# Run from the repository root with R_LIBS pointing to a clean pinned build.
# Rscript test/fixtures/w77_phylo_varying_reml/generate.R [output.tsv]
suppressPackageStartupMessages(library(drmTMB))

pin <- "99bb72f653ab9517475752b94b8da2b4022c4bb3"
build <- drm_provenance()
stopifnot(identical(build$git_sha, pin), identical(build$git_dirty, FALSE))
source("tools/drmtmb_provenance_lib.R")
fingerprint <- drmtmb_provenance()

i <- seq_len(96L)
group <- rep(seq_len(12L), each = 8L)
x <- sin(0.47 * i)
z <- cos(0.31 * i)
y <- 0.2 + 0.35 * x + 0.54 * cos(1.2 * group) +
  exp(0.27 * z) * (0.21 * cos(1.87 * i) + 0.20 * sin(0.72 * i))
data <- data.frame(y, x, z, g = factor(paste0("g", group)))
tree <- ape::read.tree(text = paste0(
  "(((g1:.5,g2:.5):.5,(g3:.5,g4:.5):.5):1,",
  "((g5:.5,g6:.5):.5,(g7:.5,g8:.5):.5):1,",
  "((g9:.5,g10:.5):.5,(g11:.5,g12:.5):.5):1);"
))

varying <- bf(y ~ x + phylo(1 | g, tree = tree), sigma ~ z)
constant <- bf(y ~ x + phylo(1 | g, tree = tree), sigma ~ 1)
fits <- list(
  varying_ml = drmTMB(varying, data = data),
  constant_reml = drmTMB(constant, data = data, REML = TRUE),
  varying_reml = drmTMB(varying, data = data, REML = TRUE)
)

read_fit <- function(name, fit) {
  beta <- fixef(fit, "mu")
  scale <- fixef(fit, "sigma")
  log_sd <- fit$opt$par[names(fit$opt$par) == "log_sd_phylo"]
  stopifnot(length(log_sd) == 1L, nobs(fit) == nrow(data), is_converged(fit))
  displaced_nll <- if (name == "varying_reml") {
    objective_at(fit, at = list("fixef:sigma:z" = unname(scale[["z"]] + 0.2)))
  } else {
    NA_real_
  }
  data.frame(
    case = name, nobs = nobs(fit), loglik = as.numeric(logLik(fit)),
    mu_intercept = beta[["(Intercept)"]], mu_x = beta[["x"]],
    log_sigma = scale[["(Intercept)"]], sigma_z = if ("z" %in% names(scale)) scale[["z"]] else 0,
    log_phylo_sd = unname(log_sd), displaced_nll = displaced_nll
  )
}

reference <- do.call(rbind, Map(read_fit, names(fits), fits))
out <- commandArgs(trailingOnly = TRUE)
if (!length(out)) out <- "test/fixtures/w77_phylo_varying_reml/reference.tsv"
output <- file(out, open = "wt")
writeLines(paste0("# drmTMB ", fingerprint$version, " @ ", pin,
                  "; R namespace fingerprint ", fingerprint$code_hash), output)
write.table(reference, file = output, sep = "\t", quote = FALSE, row.names = FALSE)
close(output)
