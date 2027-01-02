# gen_2121_reml_phylo_varying_scale.R -- drmTMB references for
# test/test_2121_reml_phylo_varying_scale.jl.
#
# Run from the DRModels.jl repository root with native drmTMB (pinned 99bb72f65) and ape installed:
#   Rscript --vanilla test/parity/gen_2121_reml_phylo_varying_scale.R
# Writes test/fixtures/reml_phylo_varying_scale_2121/ref.toml: what drmTMB reports for
#   bf(y ~ x + phylo(1 | g, tree = tree), sigma ~ z), family = gaussian(), REML = TRUE and FALSE
# on the 96-row, 12-group data set of DRModels.jl#2121 (the Julia test builds the same data and
# tree inline, so no data file is written).
#   loglik  = logLik(fit)                       (restricted under REML)
#   mu      = coef(fit)$mu                      (intercept, x)
#   par     = the sigma coefficients (intercept, z) and log_sd_phylo, in that order
#   par_se  = their sdreport standard errors
#   vcov    = vcov(fit), column-major over (mu:(Intercept), mu:x, sigma:(Intercept), sigma:z);
#             under REML the mean coefficients are TMB random effects, so these are the joint
#             standard errors (#1091).
# Numbers only; no drmTMB source is copied.
suppressPackageStartupMessages({library(drmTMB); library(ape)})
out_dir <- file.path("test", "fixtures", "reml_phylo_varying_scale_2121")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
num <- function(x) formatC(x, digits = 17, format = "g")

i <- 1:96
j <- rep(1:12, each = 8)
x <- sin(0.47 * i)
z <- cos(0.31 * i)
y <- 0.2 + 0.35 * x + 0.54 * cos(1.2 * j) +
  exp(0.27 * z) * (0.21 * cos(1.87 * i) + 0.20 * sin(0.72 * i))
data <- data.frame(y = y, x = x, z = z, g = paste0("g", j))
tree <- ape::read.tree(text = paste0(
  "(((g1:.5,g2:.5):.5,(g3:.5,g4:.5):.5):1,((g5:.5,g6:.5):.5,(g7:.5,g8:.5):.5):1,",
  "((g9:.5,g10:.5):.5,(g11:.5,g12:.5):.5):1);"))

block <- function(reml) {
  f <- drmTMB(bf(y ~ x + phylo(1 | g, tree = tree), sigma ~ z),
              family = gaussian(), data = data, REML = reml)
  stopifnot(identical(as.integer(f$opt$convergence), 0L), isTRUE(f$sdr$pdHess))
  V <- vcov(f); mu <- coef(f)$mu
  stopifnot(nrow(V) == 4L, length(mu) == 2L)
  # ML keeps the mean coefficients among the optimiser's parameters, REML does not: take the last
  # three (sigma intercept, sigma z, log_sd_phylo) either way.
  par <- as.numeric(f$opt$par); par_se <- sqrt(diag(f$sdr$cov.fixed))
  stopifnot(identical(names(f$opt$par)[length(par)], "log_sd_phylo"))
  k <- (length(par) - 2L):length(par)
  c(sprintf("[%s]", if (reml) "reml" else "ml"),
    sprintf("loglik = %s", num(as.numeric(logLik(f)))),
    sprintf("mu = [%s]", paste(num(as.numeric(mu)), collapse = ", ")),
    sprintf("par = [%s]", paste(num(par[k]), collapse = ", ")),
    sprintf("par_se = [%s]", paste(num(par_se[k]), collapse = ", ")),
    sprintf("vcov = [%s]", paste(num(as.numeric(V)), collapse = ", ")), "")
}
writeLines(c(
  sprintf("drmTMB_version = \"%s\"", as.character(utils::packageVersion("drmTMB"))),
  "drmTMB_commit = \"99bb72f65\"", "nobs = 96", "",
  block(TRUE), block(FALSE)),
  file.path(out_dir, "ref.toml"))
cat("wrote", file.path(out_dir, "ref.toml"), "\n")
