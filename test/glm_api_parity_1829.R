# Optional native-R replay for issue #1829. Not invoked by the Julia test suite.
# Audit revisions: drmTMB 508e262b / DRModels.jl d1a00b38.
# Run with Rscript test/glm_api_parity_1829.R after installing the pinned drmTMB.
# Keep this deterministic design aligned with test_glm_api_parity_1829.jl.
suppressPackageStartupMessages(library(drmTMB))

cell <- rep(1:6, each = 30L)
j <- rep(1:30, times = 6L)
r <- ifelse(j %% 2L == 0L, 1L, -1L)
d <- data.frame(
  y = c(1, 1.5, 1.75, 2.25, 0.75, 1.25)[cell] + r,
  y_bin = as.integer(j <= c(10, 15, 15, 20, 6, 10)[cell]),
  k = c(4, 4, 8, 4, 3, 2)[cell] + r,
  n = c(6, 8, 10, 6, 9, 10)[cell],
  y_cnt = c(2, 4, 1, 2, 3, 6)[cell] + r,
  x = as.numeric(cell %% 2L == 0L),
  f = factor(rep(c("a", "b", "c"), each = 60L), levels = c("a", "b", "c")),
  off = log(1 + r / 4)
)
nd <- data.frame(
  x = c(0.25, 0.25, 0.25, 1.25),
  f = factor(c("c", "a", "b", "a"), levels = levels(d$f)),
  off = c(-0.2, 0, 0.3, 0.1)
)

near <- function(actual, expected, tolerance = 5e-5) {
  actual <- as.numeric(actual)
  expected <- as.numeric(expected)
  stopifnot(length(actual) == length(expected), all(is.finite(actual)),
            all(abs(actual - expected) <= tolerance * pmax(1, abs(expected))))
}

check_fit <- function(fit, reference) {
  # Compare the mean block only; Gaussian also estimates a scale parameter.
  b <- coef(fit)
  if (is.list(b) && !is.null(b$mu)) b <- b$mu
  V <- vcov(fit)
  if (is.list(V) && !is.null(V$mu)) V <- V$mu
  se <- sqrt(diag(vcov(reference)))
  if (family(reference)$family == "gaussian") {
    # stats::glm reports residual-df-adjusted SEs, not Gaussian ML SEs.
    se <- se * sqrt(df.residual(reference) / nobs(reference))
  }
  near(unlist(b, use.names = FALSE)[1:4], coef(reference))
  near(sqrt(diag(V))[1:4], se)
  near(logLik(fit), logLik(reference), tolerance = 1e-7)
  for (scale in c("link", "response")) {
    near(predict(fit, nd, type = scale), predict(reference, nd, type = scale))
  }
  invisible(fit)
}

check_fit(
  drmTMB(bf(y ~ x + f), family = gaussian(), data = d),
  stats::glm(y ~ x + f, family = gaussian(), data = d)
)
check_fit(
  drmTMB(bf(y_bin ~ x + f), family = binomial(), data = d),
  stats::glm(y_bin ~ x + f, family = binomial(), data = d)
)
check_fit(
  drmTMB(bf(cbind(k, n - k) ~ x + f), family = binomial(), data = d),
  stats::glm(cbind(k, n - k) ~ x + f, family = binomial(), data = d)
)
check_fit(
  drmTMB(bf(y_cnt ~ x + f), family = poisson(), data = d),
  stats::glm(y_cnt ~ x + f, family = poisson(), data = d)
)
check_fit(
  drmTMB(bf(y_cnt ~ x + f + offset(off)), family = poisson(), data = d),
  stats::glm(y_cnt ~ x + f + offset(off), family = poisson(), data = d)
)

w <- rep(2L, nrow(d))
check_fit(
  drmTMB(bf(y_cnt ~ x + f), family = poisson(), data = d, weights = w),
  stats::glm(y_cnt ~ x + f, family = poisson(), data = rbind(d, d))
)

d_na <- d[c("y", "x", "f")]
d_na$x[3L] <- NA_real_
d_na$y[61L] <- NA_real_
check_fit(
  drmTMB(bf(y ~ x + f), family = gaussian(), data = na.omit(d_na)),
  stats::glm(y ~ x + f, family = gaussian(), data = d_na, na.action = na.omit)
)

message("GLM parity checks passed for the native drmTMB fits (#1829).")
