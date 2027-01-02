# Run from the repository root with drmTMB installed.
# Rscript test/fixtures/w74_skewnormal_sd/generate.R [output-directory]
# Record the build with Rscript tools/drmtmb_provenance.R --toml.
library(drmTMB)
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args)) args[[1L]] else "test/fixtures/w74_skewnormal_sd"

# Same error law for both responses. Only the random-effect loading differs.
set.seed(20261229)
g <- rep(seq_len(24), each = 12)
x <- rnorm(length(g))
z <- rep(c(-1, 1), 12)[g]
u <- exp(-0.42 + 0.28 * z) * rnorm(24)[g]
e <- 0.65 * (2 * abs(rnorm(length(g))) + rnorm(length(g))) / sqrt(5)
mu <- 1 + 0.7 * x
d <- data.frame(y = mu + e + u, slope = mu + e + x * u, x, g = factor(g), z)

reference <- function(model, formula, multiplier = 1) {
    dat <- d
    dat$y <- dat$y * multiplier
    dat$slope <- dat$slope * multiplier
    fit <- drmTMB(formula, family = skew_normal(), data = dat)
    tab <- summary(fit)$coefficients
    stopifnot(fit$opt$convergence == 0, all(is.finite(tab[, "estimate"])),
              all(is.finite(tab[, "std_error"])), all(tab[, "std_error"] > 0))
    data.frame(model, multiplier, loglik = as.numeric(logLik(fit)),
               term = rownames(tab), estimate = tab[, "estimate"],
               se = tab[, "std_error"], row.names = NULL)
}
intercept <- bf(y ~ x + (1 | g), sigma ~ 1, nu ~ 1, sd(g) ~ 1)
varying <- bf(y ~ x + (1 | g), sigma ~ 1, nu ~ 1, sd(g) ~ z)
slope <- bf(slope ~ x + (0 + x | g), sigma ~ 1, nu ~ 1, sd(g, coef = "x") ~ z)
hetero <- bf(y ~ x + (1 | g), sigma ~ 1 + x, nu ~ 1, sd(g) ~ 1)
results <- rbind(reference("intercept", intercept), reference("varying", varying),
                 reference("varying", varying, 1e-4), reference("slope", slope),
                 reference("slope", slope, 1e-4), reference("slope", slope, 1e-6),
                 reference("hetero", hetero), reference("hetero", hetero, 1e-4),
                 reference("hetero", hetero, 1e-6))
# Preserve the binary64 inputs, including the last digits that can change
# the stopping point of a small-response fit.
for (name in c("y", "slope", "x")) d[[name]] <- sprintf("%.17g", d[[name]])
write.table(d, file.path(out, "data.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(results, file.path(out, "reference.tsv"), sep = "\t", quote = FALSE,
            row.names = FALSE)
