# Generates pearson_<family>.csv for the families added to `residuals(fit; type = :pearson)`
# on 2026-12-25. Run on a machine with drmTMB:
#   Rscript make_pearson_families_fixture.R <output directory>
# The committed files come from drmTMB 0.9.0 (main at 5adfdaf9b), R 4.6.1.
# Each CSV has the data and R's residuals(fit, type = "pearson") of one fixed-effect fit. The
# optimiser tolerances are tighter than the defaults so that the 1e-6 comparison tests the
# residual and not where nlminb() stopped.
suppressPackageStartupMessages(library(drmTMB))
out <- commandArgs(trailingOnly = TRUE)[1]
ctl <- drm_control(optimizer = list(rel.tol = 1e-15, x.tol = 1e-12, eval.max = 5000, iter.max = 5000))
fit1 <- function(form, family, d) drmTMB(form, family = family, data = d, control = ctl)
set.seed(20261225)
n <- 300
x <- rnorm(n)
zero <- function(p) rbinom(n, 1, p) == 1
pos_nb2 <- function(mu, size) {
  p0 <- dnbinom(0, mu = mu, size = size)
  qnbinom(runif(length(mu), p0, 1), mu = mu, size = size)
}
mu_count <- exp(0.7 + 0.4 * x)
m01 <- plogis(0.2 + 0.6 * x)
trials <- sample(2:15, n, replace = TRUE)
u01 <- runif(n)
cells <- list(
  student = list(d = data.frame(y = 0.5 + 0.8 * x + exp(-0.3 + 0.2 * x) * rt(n, 5), x = x),
    form = bf(mu = y ~ x, sigma = ~ x, nu = ~ 1), family = student()),
  skewnormal = list(d = data.frame(y = 0.5 + 0.8 * x + 0.7 * (rgamma(n, 4) - 4) / 2, x = x),
    form = bf(mu = y ~ x, sigma = ~ 1, nu = ~ 1), family = skew_normal()),
  tweedie = list(d = data.frame(y = vapply(exp(0.4 + 0.5 * x), function(m) {
      k <- rpois(1, m^0.5 / (0.8 * 0.5)); if (k == 0) 0 else rgamma(1, k, scale = 0.8 * 0.5 * m^0.5)
    }, 0), x = x),
    form = bf(mu = y ~ x, sigma = ~ 1, nu = ~ 1), family = tweedie()),
  zeroonebeta = list(d = data.frame(y = ifelse(u01 < 0.08, 0, ifelse(u01 > 0.88, 1,
      rbeta(n, m01 * 6, (1 - m01) * 6))), x = x),
    form = bf(mu = y ~ x, sigma = ~ 1, zoi = ~ x, coi = ~ 1), family = zero_one_beta()),
  betabinomial = list(d = { s <- rbinom(n, trials, rbeta(n, m01 * 4, (1 - m01) * 4))
      data.frame(s = s, fl = trials - s, x = x) },
    form = bf(mu = cbind(s, fl) ~ x, sigma = ~ 1), family = beta_binomial()),
  cumulativelogit = list(d = data.frame(y = findInterval(0.9 * x + rlogis(n), c(-1, 0.3, 1.6)) + 1, x = x),
    form = bf(mu = y ~ x), family = cumulative_logit()),
  zipoisson = list(d = data.frame(y = ifelse(zero(0.25), 0, rpois(n, mu_count)), x = x),
    form = bf(mu = y ~ x, zi = ~ x), family = poisson()),
  zinbinom2 = list(d = data.frame(y = ifelse(zero(0.25), 0, rnbinom(n, mu = 2 * mu_count, size = 4)), x = x),
    form = bf(mu = y ~ x, sigma = ~ 1, zi = ~ 1), family = nbinom2()),
  truncnbinom2 = list(d = data.frame(y = pos_nb2(mu_count, 3), x = x),
    form = bf(mu = y ~ x, sigma = ~ x), family = truncated_nbinom2()),
  hurdlenbinom2 = list(d = data.frame(y = ifelse(zero(0.3), 0, pos_nb2(mu_count, 3)), x = x),
    form = bf(mu = y ~ x, sigma = ~ 1, hu = ~ x), family = truncated_nbinom2())
)
for (nm in names(cells)) {
  cl <- cells[[nm]]
  d <- cl$d
  # An ordered response goes in as an ordered factor; the CSV keeps its number.
  dfit <- if (nm == "cumulativelogit") transform(d, y = factor(y, ordered = TRUE)) else d
  fit <- fit1(cl$form, cl$family, dfit)
  r <- as.numeric(residuals(fit, type = "pearson"))
  stopifnot(length(r) == n, all(is.finite(r)))
  g <- max(abs(fit$obj$gr(fit$opt$par)))
  cat(sprintf("%-16s model_type %-18s max|gr| %.1e logLik %.6f\n", nm, fit$model$model_type, g, logLik(fit)))
  write.csv(cbind(format(d, digits = 17, trim = TRUE), r_pearson = format(r, digits = 17, trim = TRUE)),
            file.path(out, paste0("pearson_", nm, ".csv")), row.names = FALSE, quote = FALSE)
}
