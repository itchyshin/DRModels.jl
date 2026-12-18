# Generate native drmTMB outputs for the truncated NB2 slope-SD parity test.
# Run from the DRModels.jl root with the reference build on R_LIBS_USER:
# Rscript --vanilla test/fixtures/parity_trunc_nb2_slope_sd/generate.R <drmTMB-source-sha>
suppressPackageStartupMessages(library(drmTMB))

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L, grepl("^[0-9a-f]{40}$", args[[1L]]))
out <- file.path("test", "fixtures", "parity_trunc_nb2_slope_sd")
set.seed(121201)
groups <- 30L
g <- rep(seq_len(groups), each = 12L)
z_group <- seq(-1, 1, length.out = groups)
x <- rnorm(length(g))
b <- rnorm(groups, sd = exp(-0.25 + 0.55 * z_group))
mu <- exp(0.45 + 0.35 * x + b[g] * x)
draw_positive <- function(mean) {
  y <- 0L
  while (y == 0L) y <- rnbinom(1L, size = 3, mu = mean)
  y
}
d <- data.frame(y = vapply(mu, draw_positive, numeric(1)), x = x,
                z = z_group[g], g = g)
d$g <- factor(d$g)
term <- 'sd(g, coef = "x")'
fit <- drmTMB(
  bf(y ~ x + (0 + x | g), sigma ~ 1, sd(g, coef = "x") ~ z),
  family = truncated_nbinom2(), data = d
)
theta <- c(coef(fit, dpar = "mu"), coef(fit, dpar = "sigma"), coef(fit, dpar = term))
max_grad <- max(abs(fit$obj$gr(fit$opt$par)))
stopifnot(is_converged(fit), length(theta) == 5L, max_grad < 1e-6)
nd <- data.frame(x = c(-0.3, 0, 0.5), z = c(0.8, -0.75, 0.15),
                 g = factor(c(20L, 3L, 13L), levels = levels(d$g)))
pred_sd <- predict(fit, newdata = nd, dpar = term, type = "response")
stopifnot(all(is.finite(pred_sd)), all(pred_sd > 0))

vec <- function(x) paste0("[", paste(sprintf("%.17g", x), collapse = ", "), "]")
scalar <- function(x) sprintf("%.17g", x)
write.csv(d, file.path(out, "data.csv"), row.names = FALSE, quote = FALSE)
write.csv(nd, file.path(out, "newdata.csv"), row.names = FALSE, quote = FALSE)
writeLines(c(
  sprintf('drmTMB_version = "%s"', packageVersion("drmTMB")),
  sprintf('drmTMB_source = "%s"', args[[1L]]),
  sprintf('R_version = "%s"', getRversion()),
  paste("max_grad =", scalar(max_grad)),
  paste("loglik =", scalar(logLik(fit))),
  paste("theta =", vec(theta)),
  paste("sd =", vec(pred_sd))
), file.path(out, "reference.toml"))
