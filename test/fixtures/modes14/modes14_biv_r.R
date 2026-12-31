# Regenerates the R reference values for test/test_fitted_modes_biv_re.jl (conditional `fitted(fit)` on
# the bivariate Gaussian `(1 | p | g)` fits of lane draft #1320).
# Reference made with drmTMB 0.8.1 on Totoro, R 4.6.1:
#
#   DRMTMB_LIB=~/drm_campaign_20261108/Rlib Rscript modes14_biv_r.R ../p17_fitted/data.csv modes14_biv_reference.csv
#
# Per cell and used row: `cond` = drmTMB `fitted()` (modes included, the default); `pop` = the same E[Y]
# with every random effect at zero (predict(newdata = d), then the family's own mean formula). Bivariate
# cells have `cond`/`pop` for response 1 and `cond2`/`pop2` for response 2 (drmTMB stacks them as the two
# columns mu1, mu2). `ll` is the log-likelihood, `conv` the optimiser code. The no-random-effect cells (NR)
# fix the definition of `fitted` per family.
args <- commandArgs(TRUE)
.libPaths(c(Sys.getenv("DRMTMB_LIB"), .libPaths()))
suppressPackageStartupMessages(library(drmTMB))
d <- read.csv(args[1], stringsAsFactors = FALSE, na.strings = "NA")
for (v in c("g", "g2", "h", "f", "f2", "gna", "gu", "y_cat")) d[[v]] <- factor(d[[v]])
pois <- stats::poisson(link = "log")
bin <- stats::binomial(link = "logit")

cells <- list(
  list(id = "G|gauss|RE=(1|p|g)|rho=1", fit = function(d) drmTMB(bf(mu1 = y1 ~ x1 + (1 | p | g), mu2 = y2 ~ x2 + (1 | p | g), sigma1 = ~ 1, sigma2 = ~ 1, rho12 = ~ 1), family = biv_gaussian(), data = d)),
  list(id = "G|gauss|RE=(1|p|g)|rho=x1", fit = function(d) drmTMB(bf(mu1 = y1 ~ x1 + (1 | p | g), mu2 = y2 ~ x2 + (1 | p | g), sigma1 = ~ 1, sigma2 = ~ 1, rho12 = ~ x1), family = biv_gaussian(), data = d)),
  list(id = "G|gauss|RE=(1|p|g)|sigma1=x1", fit = function(d) drmTMB(bf(mu1 = y1 ~ x1 + (1 | p | g), mu2 = y2 ~ x2 + (1 | p | g), sigma1 = ~ x1, sigma2 = ~ 1, rho12 = ~ 1), family = biv_gaussian(), data = d)),
  list(id = "G|gauss|RE=(1|p|g)|REML", fit = function(d) drmTMB(bf(mu1 = y1 ~ x1 + (1 | p | g), mu2 = y2 ~ x2 + (1 | p | g), sigma1 = ~ 1, sigma2 = ~ 1, rho12 = ~ 1), family = biv_gaussian(), data = d, REML = TRUE)),
  list(id = "NR|biv_gauss", fit = function(d) drmTMB(bf(mu1 = y1 ~ x1, mu2 = y2 ~ x2, sigma1 = ~ 1, sigma2 = ~ 1, rho12 = ~ 1), family = biv_gaussian(), data = d))
)

pr <- function(fit, d, dpar) as.numeric(predict(fit, newdata = d, dpar = dpar, type = "response"))
pop_value <- function(fit, d, id) {
  mt <- fit$model$model_type
  if (mt == "biv_gaussian") return(cbind(pr(fit, d, "mu1"), pr(fit, d, "mu2")))
  if (mt == "cumulative_logit") return(drmTMB:::ordinal_expected_score(fit, newdata = d))
  mu <- pr(fit, d, "mu")
  switch(mt,
    lognormal = exp(mu + pr(fit, d, "sigma")^2 / 2),
    zi_poisson = , zi_nbinom2 = (1 - pr(fit, d, "zi")) * mu,
    truncated_nbinom2 = drmTMB:::truncated_nbinom2_mean(mu, pr(fit, d, "sigma")),
    hurdle_nbinom2 = drmTMB:::hurdle_nbinom2_mean(mu, pr(fit, d, "sigma"), pr(fit, d, "hu")),
    mu)
}

out <- list()
for (cl in cells) {
  fit <- suppressWarnings(cl$fit(d))
  cond <- fitted(fit)
  pop <- tryCatch(pop_value(fit, d, cl$id), error = function(e) NULL)
  cond <- as.matrix(cond)
  n <- nrow(cond)
  popm <- if (is.null(pop)) matrix(NA_real_, n, ncol(cond)) else as.matrix(pop)
  if (nrow(popm) != n) popm <- matrix(NA_real_, n, ncol(cond))
  second <- ncol(cond) > 1
  out[[cl$id]] <- data.frame(cell = cl$id, row = seq_len(n), cond = cond[, 1], pop = popm[, 1],
                             cond2 = if (second) cond[, 2] else NA_real_,
                             pop2 = if (second) popm[, 2] else NA_real_,
                             ll = as.numeric(logLik(fit)), conv = fit$opt$convergence)
  cat("OK", cl$id, n, as.numeric(logLik(fit)), fit$opt$convergence, "\n")
}
write.csv(do.call(rbind, out), args[2], row.names = FALSE)
