# Generates the 200-tip q4 phylo fixture (tree.nwk + phylo200.csv). Same DGP as the
# 40-tip scorecard q4 data (gen_data.R), with 200 tips x 2 obs = 400 rows.
# Usage: Rscript make_fixture.R <outdir>
args <- commandArgs(TRUE); out <- if (length(args)) args[1] else "."
suppressMessages(library(ape))
set.seed(20261203)
sp <- 200; tr <- rcoal(sp); tr$tip.label <- sprintf("s%03d", 1:sp)
write.tree(tr, file.path(out, "tree200.nwk"))
Cm <- vcv(tr, corr = TRUE)
Sa <- diag(c(.8, .7, .4, .4)) %*% matrix(c(1, .6, 0, 0, .6, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1), 4) %*% diag(c(.8, .7, .4, .4))
Aq <- t(chol(Cm)) %*% matrix(rnorm(sp * 4), sp, 4) %*% chol(Sa)
species <- rep(tr$tip.label, each = 2); np <- length(species)
x <- rnorm(np); ix <- match(species, tr$tip.label)
c1 <- rnorm(np, 2 + 0.5 * x + Aq[ix, 1], exp(-0.7 + Aq[ix, 3]))
c2 <- rnorm(np, -1 + 0.3 * x + Aq[ix, 2], exp(-0.5 + Aq[ix, 4]))
d <- data.frame(species, x = signif(x, 6), c1 = signif(c1, 6), c2 = signif(c2, 6))
write.csv(d, file.path(out, "phylo200.csv"), row.names = FALSE, quote = FALSE)
