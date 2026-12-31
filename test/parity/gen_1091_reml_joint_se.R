# gen_1091_reml_joint_se.R -- drmTMB references for test/test_1091_reml_joint_mean_se.jl.
#
# Run from the DRModels.jl repository root with native drmTMB and ape installed:
#   Rscript --vanilla test/parity/gen_1091_reml_joint_se.R
# Writes test/fixtures/reml_joint_se_1091/<case>/{data.csv, tree.newick, ref.toml}: simulated
# data (and ape::carnivora), the tree, and what drmTMB reports for a REML fit of
#   bf(y ~ x [+ z] + phylo(1 | species, tree = tree), sigma ~ 1), family = gaussian(), REML = TRUE
# `vcov` is drmTMB's vcov(fit) (mean coefficients, then log sigma), column-major. Under REML
# the mean coefficients are TMB random effects, so these are the JOINT standard errors from
# sdreport, (X'V^-1 X)^-1 + G Vvv G', not the conditional GLS ones (#1091).
# `par` / `par_se` are opt$par (log sigma, log sd_phylo) and their sdreport SEs.
# Numbers and data only; no drmTMB source is copied.
suppressPackageStartupMessages({library(drmTMB); library(ape)})
out_root <- file.path("test", "fixtures", "reml_joint_se_1091")
num <- function(x) formatC(x, digits = 17, format = "g")
sim <- function(seed, p, reps, sdp, sde, nx = 1, miss = 0) {
  set.seed(seed)
  tree <- ape::rcoal(p); tree$tip.label <- sprintf("sp%03d", seq_len(p))
  tree$edge.length <- tree$edge.length / max(ape::node.depth.edgelength(tree))
  A <- ape::vcv(tree, corr = TRUE)
  u <- as.numeric(t(chol(A)) %*% rnorm(p, 0, sdp)); names(u) <- rownames(A)
  m <- if (length(reps) == 1) rep(reps, p) else sample(reps, p, replace = TRUE)
  sp <- rep(tree$tip.label, m); n <- length(sp)
  d <- data.frame(species = sp, x = rnorm(n))
  eta <- 0.4 + 0.7 * d$x + u[sp]
  if (nx == 2) { d$z <- rbinom(n, 1, 0.4); eta <- eta - 0.5 * d$z }
  d$y <- eta + rnorm(n, 0, sde)
  if (miss > 0) d$y[sample(n, round(miss * n))] <- NA
  list(tree = tree, data = d)
}
carn <- function() {
  utils::data("carnivora", package = "ape", envir = environment())
  cv <- get("carnivora", envir = environment())
  cv$Species <- gsub(" ", "_", as.character(cv$Species))
  cv <- cv[!is.na(cv$SB) & !is.na(cv$SW) & !duplicated(cv$Species), ]
  for (k in c("SuperFamily", "Family", "Genus", "Species")) cv[[k]] <- factor(as.character(cv[[k]]))
  tr <- ape::compute.brlen(ape::as.phylo(~SuperFamily/Family/Genus/Species, data = cv), method = "Grafen")
  tr <- ape::multi2di(tr, random = FALSE)
  tr$edge.length[tr$edge.length <= 0] <- 1e-6
  tr$node.label <- NULL
  dep <- ape::node.depth.edgelength(tr); n <- ape::Ntip(tr)
  te <- match(seq_len(n), tr$edge[, 2])
  tr$edge.length[te] <- tr$edge.length[te] + (max(dep[seq_len(n)]) - dep[seq_len(n)])
  tr$edge.length <- tr$edge.length / max(ape::node.depth.edgelength(tr)[seq_len(n)])
  list(tree = tr, data = data.frame(species = cv$Species, y = log(cv$SB), x = log(cv$SW)))
}
cases <- list(
  rep3       = function() sim(20261223, 30, 3, 1.0, 0.5),            # 3 rows per species
  single2x   = function() sim(20261224, 80, 1, 0.8, 0.6, nx = 2),    # 1 row per species, 2 covariates
  unbalanced = function() sim(20261225, 25, 1:6, 0.4, 0.8),          # 1 to 6 rows, weak signal
  missing    = function() sim(20261226, 30, 4, 1.0, 0.5, miss = 0.2),  # 24 of 120 responses NA
  carnivora  = carn                                                  # ape::carnivora, taxonomic tree
)
for (nm in names(cases)) {
  g <- cases[[nm]](); tree <- g$tree; d <- g$data
  assign("tree", tree, envir = globalenv())
  form <- if ("z" %in% names(d)) bf(y ~ x + z + phylo(1 | species, tree = tree), sigma ~ 1) else
    bf(y ~ x + phylo(1 | species, tree = tree), sigma ~ 1)
  dir <- file.path(out_root, nm); dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  utils::write.csv(d, file.path(dir, "data.csv"), row.names = FALSE, na = "NA")
  ape::write.tree(tree, file.path(dir, "tree.newick"), digits = 17)
  f <- drmTMB(form, family = gaussian(), data = d, REML = TRUE)
  stopifnot(identical(as.integer(f$opt$convergence), 0L), isTRUE(f$sdr$pdHess))
  V <- vcov(f); mu <- coef(f)$mu
  stopifnot(identical(rownames(V), c(paste0("mu:", names(mu)), "sigma:(Intercept)")),
            identical(names(f$opt$par), c("beta_sigma", "log_sd_phylo")))
  writeLines(c(
    sprintf("drmTMB_version = \"%s\"", as.character(utils::packageVersion("drmTMB"))),
    sprintf("loglik = %s", num(as.numeric(logLik(f)))),
    sprintf("nobs = %d", as.integer(stats::nobs(f))),
    sprintf("mu = [%s]", paste(num(as.numeric(mu)), collapse = ", ")),
    sprintf("par = [%s]", paste(num(as.numeric(f$opt$par)), collapse = ", ")),
    sprintf("par_se = [%s]", paste(num(sqrt(diag(f$sdr$cov.fixed))), collapse = ", ")),
    sprintf("vcov = [%s]", paste(num(as.numeric(V)), collapse = ", "))),
    file.path(dir, "ref.toml"))
  cat(nm, "logLik", num(as.numeric(logLik(f))), "\n")
}
