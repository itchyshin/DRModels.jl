# Regenerates the R/drmTMB reference numbers pinned in
# test/test_lognormal_phylo_se_parity.jl from the committed data.csv + tree.nwk.
# Run from the repo root:
#   OPENBLAS_NUM_THREADS=1 Rscript test/data/lognormal_phylo_se_r_parity/r_reference.R
# Versions used for the pinned values: R 4.6.1, drmTMB 0.9.0 (Totoro, Dec 2026).
suppressPackageStartupMessages({library(drmTMB); library(ape)})
dir <- "test/data/lognormal_phylo_se_r_parity"
d <- read.csv(file.path(dir, "data.csv"))
d$species <- factor(d$species)
tree <- read.tree(file.path(dir, "tree.nwk"))
cat("R", R.version.string, "| drmTMB", as.character(packageVersion("drmTMB")), "\n")
show <- function(label, fit) {
  cat("\n==", label, "==\n")
  cat("logLik:", format(as.numeric(logLik(fit)), digits = 15), "\n")
  sm <- summary(fit)
  print(sm)
  se <- sqrt(diag(vcov(fit)))
  print(format(se, digits = 15), quote = FALSE)
}
show("lognormal",
     drmTMB(bf(yln ~ x + phylo(1 | species, tree = tree), sigma ~ 1),
            family = lognormal(), data = d))
show("gaussian",
     drmTMB(bf(y ~ x + phylo(1 | species, tree = tree), sigma ~ 1),
            family = gaussian(), data = d))
