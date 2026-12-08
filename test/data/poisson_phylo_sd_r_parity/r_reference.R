# Regenerates the R/drmTMB reference numbers pinned in
# test/test_poisson_phylo_sd_se_parity.jl from the committed data.csv + tree.nwk.
# Run from the repo root:
#   OPENBLAS_NUM_THREADS=1 Rscript test/data/poisson_phylo_sd_r_parity/r_reference.R
# Versions used for the pinned values: R 4.6.1, drmTMB 0.9.0 (Totoro, Dec 2026).
# Note: R standardises the tree to unit height, so its log-SD intercept differs from
# Julia's raw-branch-length one by log(sqrt(tree height)); the test accounts for this.
suppressPackageStartupMessages({library(drmTMB); library(ape)})
dir <- "test/data/poisson_phylo_sd_r_parity"
d <- read.csv(file.path(dir, "data.csv"))
d$species <- factor(d$species)
tree <- read.tree(file.path(dir, "tree.nwk"))
cat("R", R.version.string, "| drmTMB", as.character(packageVersion("drmTMB")), "\n")
fit <- drmTMB(bf(ypo ~ x + phylo(1 | species, tree = tree),
                 sd(species, level = "phylogenetic") ~ spz),
              family = poisson(), data = d)
cat("convergence:", fit$opt$convergence, "\n")
cat("logLik:", format(as.numeric(logLik(fit)), digits = 15), "\n")
s <- summary(fit$sdreport, "fixed")
print(format(s, digits = 15), quote = FALSE)
