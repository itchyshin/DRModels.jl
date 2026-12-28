# Run with drmTMB built from 01818d55ffdd94a0aa81c098c0b88c37a10ec8e4:
# Rscript test/fixtures/w63_exceedance/generate.R test/fixtures/w63_exceedance
suppressPackageStartupMessages(library(drmTMB))
TMB::openmp(1, DLL = "drmTMB")
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1, packageVersion("drmTMB") == "0.9.0")
set.seed(2050)
g <- rep(seq_len(12), each = 16)
n <- length(g)
x <- rnorm(n)
u <- rnorm(12, sd = 0.85)[g]
d <- data.frame(g, x,
  gaussian = 1.2 + 0.65 * x + u + exp(-0.6 + 0.25 * x) * rnorm(n),
  lognormal = exp(0.2 + 0.50 * x + u + exp(-0.7 + 0.15 * x) * rnorm(n)),
  ordinal = findInterval(0.65 * x + u + rlogis(n), c(-1.1, -0.1, 1.2)) + 1L
)
fit <- list(
  gaussian = drmTMB(bf(gaussian ~ x + (1 | g), sigma ~ x), data = d),
  lognormal = drmTMB(bf(lognormal ~ x + (1 | g), sigma ~ x), family = lognormal(), data = d),
  ordinal = drmTMB(bf(ordinal ~ x + (1 | g)), family = cumulative_logit(), data = d)
)
stopifnot(all(vapply(fit, is_converged, logical(1))))

cutoff <- c(gaussian = 1.1, lognormal = 1.6, ordinal = 1.75)
rows <- c(160, 19, 88, 19, 173, 14)
fresh <- data.frame(x = d$x[rows],
  gaussian = c(-1, 1, 3, 2, 0.7, 1.5),
  lognormal = c(0, 1.6, 2, 3, 0.75, -1),
  ordinal = c(0.999, 1, 1.75, 2, 3.99, 4)
)
tail_reference <- function(f, thresholds, newdata = NULL) {
  upper <- exceedance(f, thresholds, newdata = newdata)
  lower <- exceedance(f, thresholds, newdata = newdata, lower.tail = TRUE)
  stopifnot(identical(attr(upper, "calibrated"), FALSE),
            identical(attr(lower, "calibrated"), FALSE))
  cbind(upper, lower)
}
reference <- function(thresholds, newdata = NULL) {
  fields <- lapply(names(fit), function(family) {
    tails <- tail_reference(fit[[family]], thresholds[[family]], newdata)
    colnames(tails) <- paste(family, c("upper", "lower"), sep = "_")
    tails
  })
  do.call(cbind, fields)
}
options(digits = 17)
write.csv(d, file.path(args, "data.csv"), row.names = FALSE)
write.csv(reference(as.list(cutoff)), file.path(args, "fitted.csv"), row.names = FALSE)
write.csv(cbind(fresh, reference(fresh, fresh["x"])), file.path(args, "fresh.csv"), row.names = FALSE)
