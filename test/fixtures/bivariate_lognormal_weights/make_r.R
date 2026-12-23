# Run from the repository root with a pinned drmTMB installation.
# Rscript test/fixtures/bivariate_lognormal_weights/make_r.R
suppressMessages(library(drmTMB))
d <- read.csv("test/fixtures/weights_re/data_weights.csv")
d$y1 <- exp(d$y1)
d$y2 <- exp(d$y2)
form <- bf(mu1 = y1 ~ x1, mu2 = y2 ~ x2, sigma1 = ~1, sigma2 = ~1, rho12 = ~1)
fit <- drmTMB(form, family = biv_lognormal(), data = d)
stopifnot(any(d$wz == 0), any(d$wz %% 1 != 0), is_converged(fit))

# The public R wrapper refuses weights for this family. Rebuild its native TMB
# objective using the fitted model's data, parameter blocks and map.
spec <- fit$model
build_objective <- function(data) {
  TMB::MakeADFun(data = data, parameters = spec$start, map = spec$map,
                 random = spec$tmb_random_names, DLL = "drmTMB", silent = TRUE)
}
unit <- build_objective(spec$tmb_data)
unit_nll <- as.numeric(unit$fn(fit$opt$par))
stopifnot(all(spec$tmb_data$weights == 1),
          abs(unit_nll + as.numeric(logLik(fit))) <= 1e-8,
          abs(2 * (unit_nll + length(unit$par)) - AIC(fit)) <= 1e-8)

weighted_data <- spec$tmb_data
weighted_data$weights <- d$wz
weighted <- build_objective(weighted_data)
opt <- nlminb(
  fit$opt$par, weighted$fn, weighted$gr,
  control = list(eval.max = 1000, iter.max = 1000, rel.tol = 1e-12, x.tol = 1e-12)
)
stopifnot(opt$convergence == 0)
theta <- opt$par
score <- as.numeric(weighted$gr(theta))
if (max(abs(score)) > 1e-5) {
  curvature <- optimHess(theta, weighted$fn, weighted$gr)
  theta <- theta - solve(curvature, score)
}
nll <- as.numeric(weighted$fn(theta))
stopifnot(nll <= opt$objective + 1e-10, max(abs(weighted$gr(theta))) <= 1e-5)

# Independent check using the public weighted Gaussian fit on the log scale.
d$y1 <- log(d$y1)
d$y2 <- log(d$y2)
gaussian <- drmTMB(form, family = biv_gaussian(), data = d, weights = wz)
jacobian <- sum(d$wz * (d$y1 + d$y2))
stopifnot(is_converged(gaussian),
          abs(nll + as.numeric(logLik(gaussian)) - jacobian) <= 1e-4)

reference <- data.frame(loglik = -nll, aic = 2 * (nll + length(theta)))
write.table(
  reference, "test/fixtures/bivariate_lognormal_weights/r_reference.tsv",
  sep = "\t", quote = FALSE, row.names = FALSE
)
