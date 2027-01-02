# drmTMB oracle for exceedance (#2050). Generated outputs only.
# drmTMB 01818d55; run from this directory after make_data.jl.
library(drmTMB)
TMB::openmp(1)
d <- read.csv("data.csv")
d$g <- factor(d$g)
nd <- data.frame(x = c(-1, 0, 1), trials = c(8, 10, 12))

cases <- list(
  gaussian_re = list(bf(y_g ~ x + (1 | g), sigma ~ x), gaussian(), c(2, 2.5)),
  gaussian_sigma_re = list(bf(y_gs ~ x, sigma ~ 1 + (1 | g)), gaussian(), 1.5),
  lognormal_re = list(bf(y_ln ~ x + (1 | g), sigma ~ x), lognormal(), c(2.5, 0, -1)),
  ordinal_re = list(bf(y_ord ~ x + (1 | g)), cumulative_logit(), c(1.75, 0.5, 2, 3.99, 4)),
  poisson = list(bf(y_pois ~ x), poisson(), c(1, 2.5)),
  nbinom2 = list(bf(y_nb ~ x, sigma ~ 1), nbinom2(), 2),
  gamma = list(bf(y_gam ~ x, sigma ~ 1), Gamma(link = "log"), 2),
  beta = list(bf(y_beta ~ x, sigma ~ 1), beta_family(), 0.6),
  binomial = list(bf(cbind(succ, fail) ~ x), stats::binomial(), 4),
  beta_binomial = list(bf(cbind(bb_succ, bb_fail) ~ x, sigma ~ 1), beta_binomial(), 4),
  student = list(bf(y_t ~ x, sigma ~ 1, nu ~ 1), student(), 2)
)
out <- list()
for (name in names(cases)) {
  case <- cases[[name]]
  fit <- drmTMB(case[[1]], family = case[[2]], data = d)
  stopifnot(fit$opt$convergence == 0)
  cat(name, "pdHess", fit$sdr$pdHess, "\n")
  for (threshold in case[[3]]) {
    for (where in c("fitted", "newdata")) {
      newdata <- if (where == "newdata") nd else NULL
      above <- as.numeric(exceedance(fit, threshold, newdata = newdata))
      below <- as.numeric(exceedance(fit, threshold, newdata = newdata, lower.tail = TRUE))
      out[[length(out) + 1L]] <- data.frame(
        case = name, where = where, threshold = threshold,
        row = seq_along(above), above = above, below = below
      )
    }
  }
}
out <- do.call(rbind, out)
write.csv(format(out, digits = 12), "reference.csv", row.names = FALSE, quote = FALSE)
print(packageVersion("drmTMB"))
print(R.version.string)
