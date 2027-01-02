# Run from the checkout root with drmTMB 0.9.0 (99bb72f653ab9517475752b94b8da2b4022c4bb3).
# Rscript --vanilla test/fixtures/w62_coevolution/generate.R > /tmp/coevolution.tsv
# The 216 observations and Newick tree are the seed-548 inputs from #2039
# (DRModels.jl 616a371c). Reuse those bytes for both languages.
library(drmTMB)
stopifnot(packageVersion("drmTMB") == "0.9.0")
root <- "test/fixtures/w62_coevolution"
d <- read.delim(file.path(root, "data.tsv"))
original <- ape::read.tree(file.path(root, "tree.nwk"))
d$taxon <- factor(d$taxon, levels = rev(original$tip.label))
K <- ape::vcv(original, corr = TRUE)

report <- function(provider) {
    tree <- original
    if (provider == "doubled") tree$edge.length <- 2 * tree$edge.length
    if (provider == "relmat") {
        form <- bf(mu1 = height ~ x + relmat(1 | location | taxon, K = K),
                   mu2 = mass ~ x + relmat(1 | location | taxon, K = K),
                   sigma1 = ~1 + relmat(1 | scale | taxon, K = K),
                   sigma2 = ~1 + relmat(1 | scale | taxon, K = K))
        h <- 1
    } else {
        form <- bf(mu1 = height ~ x + phylo(1 | location | taxon, tree = tree),
                   mu2 = mass ~ x + phylo(1 | location | taxon, tree = tree),
                   sigma1 = ~1 + phylo(1 | scale | taxon, tree = tree),
                   sigma2 = ~1 + phylo(1 | scale | taxon, tree = tree))
        h <- max(diag(ape::vcv(tree)))
    }
    fit <- drmTMB(form, data = d, family = biv_gaussian())
    v <- coevolution_vc(fit)
    s <- coevolution_summary(fit)
    r <- coevolution_cor(fit)
    stopifnot(is_converged(fit), identical(v$cov, s$cov), identical(r$cor, s$cor),
              identical(v$axes, c("mu1", "mu2", "sigma1", "sigma2")),
              identical(names(s$covariance), paste(s$pair[, 1], s$pair[, 2], sep = ":")),
              identical(names(s$correlation), names(s$covariance)))
    c(multiplier = h, logLik = as.numeric(logLik(fit)), variance = v$variance,
      sd = v$sd, covariance = s$covariance, correlation = s$correlation)
}

providers <- c("tree", "doubled", "relmat")
values <- sapply(providers, report)
stopifnot(all(is.finite(values)))
write.table(data.frame(term = rownames(values), apply(values, 2, sprintf, fmt = "%.17g")),
            sep = "\t", quote = FALSE, row.names = FALSE)
